"""Fit an observed finite barrier and check passage against its physical span."""
from copy import deepcopy

import numpy as np
import torch
from scipy.optimize import least_squares

from .structure_refinement import lift, project, sample_depth


def fit_barrier(views, arrays, up, seed_depth):
    """Solve a horizontal segment with the same world endpoints in all views."""
    _, h, w = arrays["depth"].shape
    wh = np.array([w, h])
    observations = [(row["frame"], np.asarray(row["ends"])*wh-.5) for row in views]
    up = np.asarray(up, float)
    up /= np.linalg.norm(up)
    left = arrays["c2w"][0, :3, 0].copy()
    left -= (left@up)*up
    left /= np.linalg.norm(left)
    across = np.cross(up, left)
    raw = []
    for t, points in observations:
        depth = sample_depth(points, arrays, t)
        raw.append(lift(points, depth, arrays, t))
    raw = np.asarray(raw)
    center = np.median(raw.mean(axis=1), axis=0)
    displacement = raw[:,1] - raw[:,0]
    direction = np.median(displacement, axis=0)
    angle = np.arctan2(direction@across,direction@left)
    length = np.median(np.linalg.norm(displacement-(displacement@up)[:,None]*up,axis=1))
    if not np.isfinite(length) or length < 1e-5:
        return None, dict(status="unresolved",reason="degenerate_barrier_depth")
    scale = max(float(seed_depth),1e-5)
    initial = np.r_[center/scale,angle,np.log(length/scale)]

    def decode(p):
        tangent = np.cos(p[3])*left+np.sin(p[3])*across
        return p[:3]*scale + np.array([[-.5],[.5]])*np.exp(p[4])*scale*tangent

    def residual(p, use):
        ends = decode(p)
        values = [(project(ends, arrays,t)-uv).ravel()/max(wh) for i,(t,uv) in enumerate(observations) if use[i]]
        # Predicted depth regularizes the metric gauge, while reprojection drives orientation.
        values.append(((ends-np.median(raw[use],axis=0))*.025/scale).ravel())
        values.append((p[4:]-initial[4:])*.008)
        return np.concatenate(values)

    n = len(observations)
    test = np.zeros(n, dtype=bool)
    if n >= 3:
        # Use the middle frame to check agreement across a distinct held-out view.
        test[n//2] = True
    bounds = (initial-np.array([2.,2.,2.,np.pi,1.7]),initial+np.array([2.,2.,2.,np.pi,1.7]))
    solutions = [least_squares(residual, initial+np.array([0,0,0,offset,0]),
                              args=(~test,),bounds=bounds,loss="soft_l1",f_scale=.008,max_nfev=100)
                 for offset in (0.,-.8,.8)]
    best = min(solutions,key=lambda x:x.cost)
    ends = decode(best.x)
    measured = np.asarray([np.linalg.norm(project(ends,arrays,t)-uv,axis=-1) for t,uv in observations])
    error = float(np.median(measured))
    held = float(np.max(measured[test])) if test.any() else None
    diagnostic = dict(frames=[t for t,_ in observations], median_px=error, held_out_px=held)
    if error > .025*max(wh) or (held is not None and held > .06*max(wh)):
        return None, dict(diagnostic,status="unresolved",reason="barrier_endpoints_disagree_across_views")
    if any(((ends-arrays["c2w"][t,:3,3]) @ arrays["c2w"][t,:3,2] <= 0).any()
           for t,_ in observations):
        return None, dict(diagnostic,status="unresolved",reason="barrier_outside_camera")
    ends = decode(least_squares(residual,best.x,args=(np.ones(n,bool),),bounds=bounds,
                               loss="soft_l1",f_scale=.008,max_nfev=85).x)
    return ends, dict(diagnostic,status="resolved")


def reconstruct(entity, views, arrays, up):
    """Replace a provisional enclosing box with a source-verified horizontal edge."""
    root = np.asarray(entity["entity_to_world"][0])
    seed_depth = np.linalg.norm(root[:3,3]-arrays["c2w"][views[0]["frame"],:3,3])
    endpoints, check = fit_barrier(views,arrays,up,seed_depth)
    if endpoints is None:
        return None, check
    center = endpoints.mean(axis=0)
    tangent = endpoints[1]-endpoints[0]
    size = np.linalg.norm(tangent)
    tangent /= size
    up = np.asarray(up,float)
    up = up/np.linalg.norm(up)
    normal = np.cross(tangent,up)
    if np.linalg.norm(normal) < .99:
        return None, dict(check,status="unresolved",reason="barrier_not_horizontal")
    width = arrays["depth"].shape[-1]
    sizes = []
    for view in views:
        if view["thickness"] is None:
            continue
        t = view["frame"]
        depth = float((center-arrays["c2w"][t,:3,3]) @ arrays["c2w"][t,:3,2])
        sizes.append(view["thickness"]*width*depth/arrays["K"][t,1,1])
    thin = float(np.clip(np.median(sizes) if sizes else .03*size,.008*size,.12*size))
    pose = np.eye(4)
    pose[:3,:3] = np.stack((tangent,up,normal),axis=1)
    pose[:3,3] = center
    part = entity["parts"][0]
    geometry = deepcopy(entity)
    geometry["entity_to_world"] = [pose.tolist()]
    geometry["parts"] = [dict(part,canonical_to_entity=np.diag([size,thin,thin,1.]).tolist())]
    geometry["initialization"]["barrier_source_fit"] = dict(views=len(views), inferred_section=not sizes)
    return geometry, dict(check, span=float(size), section=thin)


def span_terms(progress, span):
    """Soft span residual at the same zero crossing used for vertical clearance."""
    advance = progress[1:] - progress[:-1]
    blend = (-progress[:-1] / advance.clamp_min(1e-5)).clamp(0, 1)
    where = torch.lerp(span[:-1], span[1:], blend)
    proximity = torch.minimum(progress[:-1].abs(), progress[1:].abs())
    proximity = torch.where((progress[:-1]<=0)&(progress[1:]>=0),0.,proximity)
    weight = torch.softmax(-4*proximity, dim=0)
    return (weight*torch.relu(where.abs()-1).square()).sum()


def annotate_span(hits, first, span):
    """Attach a finite-width check to sub-frame crossings."""
    for hit in hits:
        f = hit["frame"] - first
        i = min(int(f), len(span)-2)
        coordinate = float(span[i]+(f-i)*(span[i+1]-span[i]))
        hit.update(span_coordinate=coordinate,within_span=abs(coordinate) <= 1.)
    return hits


def mesh_edges(faces):
    faces = torch.as_tensor(np.asarray(faces).copy(), dtype=torch.long)
    return faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2).unique(dim=0)


def mesh_penetration(mesh, edges, kind):
    """Penetration for one or more batches of consecutive meshes."""
    from .passage_events import swept_segment_depth

    depth = swept_segment_depth(mesh[..., edges[:, 0], :], mesh[..., edges[:, 1], :], kind)
    peak = depth.amax(dim=(-1, -2)).clamp_min(0.)
    if mesh.shape[-3] > 1:
        motion = swept_segment_depth(mesh[..., :-1, :, :], mesh[..., 1:, :, :], kind)
        peak = torch.maximum(peak, motion.amax(dim=(-1, -2)))
    return peak


def sampled_penetration(samples, faces, kind="box"):
    """Check mesh edges and temporal vertex sweeps in a unit solid."""
    mesh = torch.as_tensor(np.asarray(samples), dtype=torch.float64)
    return float(mesh_penetration(mesh, mesh_edges(faces), kind))
