"""One shared solid lid and reversible states under camera-visible evidence.

Candidate repair: exact analytic rays replace filled screen-space hulls;
camera-first-hit depth replaces point-to-solid containment. Shape is selected
once for the clip, never independently per frame. No prompt-imposed angle.
"""
import numpy as np
from PIL import Image
from .hinge_sequence_v21 import lid_matrix as midplane_lid_matrix,select_sequence
from .geometry import rays,ray_interval

THICKNESS_TO_BASE_HEIGHT=(.05,.1,.2,.4,.8,1.)
ANGLES_DEG=np.arange(0.,176.,2.5)


def lid_matrix(width,thickness,length,height,theta,side=-1):
    matrix=midplane_lid_matrix(width,thickness,length,height,theta,side)
    # Lower rear edge is the fixed hinge. Closed underside touches the base rim.
    matrix[:3,3]+=matrix[:3,1]/2
    return matrix


def first_hit(matrix,origin,directions):
    inverse=np.linalg.inv(matrix)
    near,_=ray_interval(inverse[:3,:3]@origin+inverse[:3,3],directions@inverse[:3,:3].T,'box')
    return near


def surface_residual(matrix,origin,directions,observed_depth,scale):
    predicted=first_hit(matrix,origin,directions)
    valid=np.isfinite(predicted)&(predicted>0)
    # A missed ray is an occupancy mismatch, already measured by silhouette IoU.
    # Its depth is undefined. Inserting a fictitious max-depth error makes the
    # median jump when ray coverage crosses 50%, even for smooth motion.
    if not valid.any():return 1.
    error=np.minimum(np.abs(predicted[valid]-observed_depth[valid])/scale,1.)
    return float(np.median(error))


def prepare(mask,points,bundle,t,resolution):
    H,W=mask.shape;w=resolution;h=round(w*H/W)
    resize=np.array([[w/W,0,(w/W-1)/2],[0,h/H,(h/H-1)/2],[0,0,1.]])
    origin,dense=rays(resize@bundle['K'][t],bundle['c2w'][t],h,w)
    target=np.asarray(Image.fromarray(mask).resize((w,h),Image.Resampling.NEAREST),bool).ravel()
    points=np.asarray(points);depth=(points-origin)@bundle['c2w'][t,:3,2]
    valid=np.isfinite(points).all(1)&np.isfinite(depth)&(depth>0)
    if valid.sum()<12:raise ValueError('Insufficient valid source rays')
    sparse=(points[valid]-origin)/depth[valid,None]
    return dict(origin=origin,dense=dense,target=target,sparse=sparse,depth=depth[valid])


def evidence(matrix,prepared,scale):
    hit=first_hit(matrix,prepared['origin'],prepared['dense'])
    predicted=np.isfinite(hit)&(hit>0);target=prepared['target']
    iou=float((predicted&target).sum()/max((predicted|target).sum(),1))
    depth=surface_residual(matrix,prepared['origin'],prepared['sparse'],prepared['depth'],scale)
    return 1-iou+2*depth,iou,depth


def base_matrices(width,height,length,thickness):
    return [
        np.array([[width,0,0,0],[0,thickness,0,-height/2+thickness/2],[0,0,length,0],[0,0,0,1.]]),
        np.array([[thickness,0,0,-width/2+thickness/2],[0,height,0,0],[0,0,length,0],[0,0,0,1.]]),
        np.array([[thickness,0,0,width/2-thickness/2],[0,height,0,0],[0,0,length,0],[0,0,0,1.]]),
        np.array([[width,0,0,0],[0,height,0,0],[0,0,thickness,length/2-thickness/2],[0,0,0,1.]]),
        np.array([[width,0,0,0],[0,height,0,0],[0,0,thickness,-length/2+thickness/2],[0,0,0,1.]])]


def solve_hinge(lidpoints,lidmask,base_to_world,width,height,length,thickness,a,resolution=96,
                visibility_constraints=None):
    n,H,W=lidmask.shape;angles=np.deg2rad(ANGLES_DEG)
    if min(width,height,length,thickness)<=0:raise ValueError('Invalid shared lid dimensions')
    observed=[t for t in range(n) if lidmask[t].sum()>=20 and len(lidpoints[t])>=12]
    if len(observed)<3:raise ValueError('Hinge sequence not observable')
    prepared={t:prepare(lidmask[t],lidpoints[t],a,t,resolution) for t in observed}
    joint={}
    if visibility_constraints is not None:
        from .joint_visibility import prepare_constraints,visibility_rows,contract,VisibilityUnresolved
        base=[T@np.array(base_matrices(width,height,length,thickness)) for T in base_to_world]
        if len(base)==1:base=base*n
        joint=prepare_constraints(visibility_constraints,a,base)
    # The original estimate is a hypothesis, not a fixed shape or a lower bound.
    thicknesses=sorted(set([float(thickness),*[height*r for r in THICKNESS_TO_BASE_HEIGHT]]))
    alternatives=[];excluded=[]
    for side in [-1,1]:
        for candidate_thickness in thicknesses:
            costs=np.zeros((n,len(angles)));overlaps=np.zeros_like(costs);depths=np.zeros_like(costs)
            diagnostics=[]
            for t in sorted(set(observed)|set(joint)):
                T=base_to_world[0 if len(base_to_world)==1 else t]
                feasibility=[];minimum=None
                for j,theta in enumerate(angles):
                    M=T@lid_matrix(width,candidate_thickness,length,height,theta,side)
                    if t in prepared:
                        costs[t,j],overlaps[t,j],depths[t,j]=evidence(M,prepared[t],max(width,length))
                    if t in joint:
                        rows=visibility_rows(M,joint[t]);valid=all(row['passed'] for row in rows)
                        feasibility.append(valid)
                        worst=max([row['fraction'] for row in rows if row['known']],default=0.)
                        if minimum is None or worst<minimum['minimum_worst_fraction']:
                            minimum=dict(minimum_worst_fraction=worst,angle_deg=float(ANGLES_DEG[j]),rows=rows)
                        if not valid:costs[t,j]=np.inf
                if t in joint and any(row['known'] for row in minimum['rows']):
                    diagnostics.append(dict(frame=t,admissible_angles_deg=ANGLES_DEG[feasibility].tolist(),**minimum))
            unavailable=[int(t) for t in range(n) if not np.isfinite(costs[t]).any()]
            if unavailable:
                excluded.append(dict(side=side,lid_thickness=candidate_thickness,score=None,
                                     excluded_frames=unavailable,visibility_candidates=diagnostics))
                continue
            sequence,score,path=select_sequence(costs,angles)
            alternatives.append(dict(side=side,thickness=candidate_thickness,score=score,angles=sequence,path=path,
                                     costs=costs,overlaps=overlaps,depths=depths,visibility_candidates=diagnostics))
    if not alternatives:
        raise VisibilityUnresolved(dict(schema='hinge_sequence.v26',status='unresolved_joint_visibility',
            candidate_angles_deg=ANGLES_DEG.tolist(),candidate_thicknesses=thicknesses,alternatives=excluded,
            observed_frames=observed,monotonic_constraint=False,shared_shape=True,
            bindings=[dict(component=c['component'],observation=c['binding']) for c in visibility_constraints],
            policy={k:v for k,v in contract([]).items() if k in ('width','minimum_evidence_pixels','max_fraction')},training_accepted=False,
            reason='At least one observed visibility frame has no admissible angle for every shared shape/side. Fixed source, background anchors and base geometry are not changed to rescue a solution.'))
    alternatives.sort(key=lambda row:row['score']);best=alternatives[0]
    opposite=min([row['score'] for row in alternatives if row['side']!=best['side']],default=None)
    frames=[]
    for t in observed:
        T=base_to_world[0 if len(base_to_world)==1 else t]
        matrix=T@lid_matrix(width,best['thickness'],length,height,best['angles'][t],best['side'])
        hit=first_hit(matrix,prepared[t]['origin'],prepared[t]['sparse'])
        frames.append(dict(frame=t,angle_deg=float(np.rad2deg(best['angles'][t])),
                           iou=float(best['overlaps'][t,best['path'][t]]),
                           first_hit_depth_cost=float(best['depths'][t,best['path'][t]]),
                           source_ray_hit_fraction=float((np.isfinite(hit)&(hit>0)).mean())))
    report=dict(schema='hinge_sequence.v25',method='shared solid lid, lower-edge rim hinge, exact camera rays, depth conditional on ray hits, reversible temporal path',
                monotonic_constraint=False,angles_deg=np.rad2deg(best['angles']).tolist(),hinge_side=best['side'],
                score_margin=float(opposite-best['score']) if opposite is not None else None,observed_frames=observed,candidate_angles_deg=ANGLES_DEG.tolist(),
                lid_thickness=float(best['thickness']),shared_shape=True,pivot='lower_rear_edge_on_base_rim',
                candidate_thicknesses=thicknesses,thickness_to_base_height=float(best['thickness']/height),
                alternatives=[dict(side=row['side'],lid_thickness=row['thickness'],score=row['score']) for row in alternatives],
                evidence=frames,resolution=resolution,max_frame_step_deg=float(np.max(np.abs(np.diff(np.rad2deg(best['angles']))))),
                uncertainty='Single-view predicted depth and visible masks are approximate; exact rays and one shared shape do not prove true pose, thickness or joint scene visibility.')
    if visibility_constraints is not None:
        rows=[]
        for t in sorted(joint):
            T=base_to_world[0 if len(base_to_world)==1 else t]
            M=T@lid_matrix(width,best['thickness'],length,height,best['angles'][t],best['side'])
            rows.extend(visibility_rows(M,joint[t]))
        report.update(schema='hinge_sequence.v26',joint_visibility=contract(rows),
                      method=report['method']+'; bidirectional source-positive visibility hard constraints',
                      joint_visibility_bindings=[dict(component=c['component'],observation=c['binding']) for c in visibility_constraints],
                      visibility_candidates=best['visibility_candidates'],excluded_alternatives=excluded)
    return best['angles'],best['side'],report
