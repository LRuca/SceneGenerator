"""Shared arc-length path for a deformable proxy following observed obstacle sides."""
import numpy as np
import torch
from scipy.interpolate import PchipInterpolator


def obstacle_axes(assembly, axis, up):
    forward = assembly[:, 'xyz'.index(axis[-1])].clone()
    forward = forward-(forward @ up)*up
    length = forward.norm()
    if length < 1e-5:
        raise ValueError('Passage axis must lie along the support plane')
    forward = forward / length
    if axis.startswith('-'):
        forward = -forward
    return forward, torch.linalg.cross(up, forward)


def seed_path(start, finish, gates, size):
    """Place a path control at each obstacle and leave enough room to turn between them."""
    x = np.r_[start, gates[:, 0], finish]
    # These are seed waypoints. Fitting can move laterally while preserving the chosen side.
    y = np.r_[gates[0, 1], gates[:, 1], gates[-1, 1]]
    dense = np.linspace(start, finish, max(128, 24*len(x)))
    # Retain exact gate coordinates when a uniform sample nearly coincides.
    keep = np.abs(dense[:,None]-x).min(axis=1) > (finish-start)*1e-5
    sample = np.sort(np.r_[dense[keep], x])
    baseline = PchipInterpolator(x, y)(sample)
    interval = np.minimum(np.diff(x, prepend=-np.inf), np.diff(x, append=np.inf))
    span = np.minimum(interval, 3*size).clip(size*.25)
    distance = np.abs(sample[:, None]-x)/span
    modes = np.maximum(1-distance,0)**2*(1+2*np.minimum(distance,1))
    return sample, baseline, modes


def interpolate_progress(query, arc, points):
    index = torch.searchsorted(arc.detach().contiguous(), query.detach().contiguous(), right=True)
    index = index.clamp(1,len(arc)-1)
    weight = (query-arc[index-1])/(arc[index]-arc[index-1]).clamp_min(1e-8)
    return torch.lerp(points[index-1], points[index], weight[...,None])


def polyline_distance_to_disks(polyline, disks):
    """Signed clearance from a piecewise-linear planar path to circular footprints."""
    a, b = polyline[:-1], polyline[1:]
    direction = b-a
    offset = a[:,None]-disks
    weight = -(offset*direction[:,None]).sum(-1)/direction.square().sum(-1)[:,None].clamp_min(1e-12)
    return (offset+weight.clamp(0,1)[...,None]*direction[:,None]).norm(dim=-1)


def initial_progress(projected, projected_roots, arc, body_length, tracks, frames, seed_weight=.08, *, station_sign=1):
    """Pick one ordered progress sequence using source observations and a weak seed."""
    cost = ((projected-projected_roots[:,None])**2).sum(-1)*seed_weight
    for frame, station, pixel in tracks:
        query = arc+station_sign*(station-.5)*body_length
        uv = np.stack([np.interp(query, arc, projected[frame,:,i]) for i in range(2)],-1)
        cost[frame] += ((uv-pixel)**2).sum(-1)
    # A prefix minimum makes the discrete monotone fit O(frames * samples).
    scores = cost[frames[0]].copy()
    parents = []
    for t in frames[1:]:
        minimum = np.minimum.accumulate(scores)
        indices = np.maximum.accumulate(np.where(scores<=minimum,np.arange(len(arc)),0))
        parents.append(indices)
        scores = cost[t]+minimum
    index = int(np.argmin(scores))
    result = [index]
    for row in reversed(parents):
        index = row[index]
        result.append(index)
    return arc[np.array(result[::-1])]


def sample_progress(raw, initial, scale):
    """Monotone prediction with a trainable start and nonnegative interval speeds."""
    advances = initial.diff()/scale
    # A stalled image-space seed must be able to accelerate out of the frame.
    minimum_seed = advances.clamp_min(.12)
    initial_logits = minimum_seed + torch.log(-torch.expm1(-minimum_seed))
    increments = scale*torch.nn.functional.softplus(initial_logits+2*raw[1:])
    return initial[0]+raw[0]*scale+torch.cat((raw.new_zeros(1),increments.cumsum(0)))


def sweep_controls(path, arc, progress, length, count, station_sign=1):
    """Sample the occupied portion of the same route at any source time."""
    stations = torch.linspace(-.5,.5,count,device=path.device,dtype=path.dtype)
    return interpolate_progress(progress[...,None]+station_sign*length*stations,arc,path)


def evaluate_sweep(route, time, count):
    """Evaluate the stored path at a source time, including between frames."""
    path = torch.as_tensor(route['points'],dtype=torch.float64)
    arc = torch.cat((path.new_zeros(1),path.diff(dim=0).norm(dim=-1).cumsum(0)))
    progress = path.new_tensor(np.interp(time,route['times_s'],route['progress']))
    return sweep_controls(path,arc,progress,route['length'],count,route.get('station_sign',1))
