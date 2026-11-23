"""Differentiable spline sweep used by joint fitting and final mesh export."""
import numpy as np
import torch
from scipy.interpolate import CubicSpline

from .spline_box import mesh_faces, section_dimensions


def sampling_basis(count):
    knots = np.linspace(0., 1., count)
    spline = CubicSpline(knots, np.eye(count), bc_type='natural')
    sample = np.linspace(0., 1., 32)
    return spline(sample), spline(sample, 1)


def swept_vertices(controls, reference, section, basis, derivative):
    centers = basis @ controls
    tangent = torch.nn.functional.normalize(derivative @ controls, dim=-1)
    # A rotation-minimizing frame from a fixed reference is exact for the
    # planar seed. Use two candidates to avoid the pole of this frame.
    normal = reference[:, None] - (reference[:, None]*tangent).sum(-1, keepdim=True)*tangent
    fallback = torch.nn.functional.one_hot(tangent.detach().abs().argmin(-1), 3).to(tangent)
    fallback = fallback - (fallback*tangent).sum(-1, keepdim=True)*tangent
    normal = torch.nn.functional.normalize(
        torch.where(normal.norm(dim=-1, keepdim=True) > 1e-5, normal, fallback), dim=-1)
    across = torch.linalg.cross(tangent, normal)
    signs = controls.new_tensor([[-1,1],[1,1],[1,-1],[-1,-1]])
    normal_size, across_size = section.unbind()
    ring = centers[:, :, None] + (
        signs[:, 0, None]*normal[:, :, None]*normal_size/2
        + signs[:, 1, None]*across[:, :, None]*across_size/2)
    return ring.flatten(1, 2)


def ray_hits(mesh, faces, origin, direction, smoothing):
    """Exact camera-Z first hits, with a soft margin for silhouette gradients."""
    a, b, c = mesh[:, faces].unbind(2)
    edge1, edge2 = b-a, c-a
    direction = direction[:, :, None, :]
    h = torch.linalg.cross(direction, edge2[:, None])
    det = (h*edge1[:, None]).sum(-1)
    valid = det.abs() > 1e-9
    inv = torch.where(valid, det, 1.).reciprocal()
    s = origin[:, :, None] - a[:, None]
    u = (s*h).sum(-1)*inv
    q = torch.linalg.cross(s, edge1[:, None])
    v = (direction*q).sum(-1)*inv
    depth = (q*edge2[:, None]).sum(-1)*inv
    front = valid & (depth > 1e-6)
    margin = torch.stack([u, v, 1-u-v]).amin(0)
    hits = front & (margin >= -1e-7)
    nearest = torch.where(hits, depth, torch.inf).amin(-1)

    # Barycentric margin times triangle altitude approximates metric distance
    # to its edge. Account for the different scales of thin mesh triangles.
    area = torch.linalg.cross(edge1, edge2).norm(dim=-1)
    edges = torch.stack([edge2.norm(dim=-1), edge1.norm(dim=-1),
                         (edge2-edge1).norm(dim=-1)]).clamp_min(1e-8)
    altitude = area[None] / edges
    signed = (torch.stack([u, v, 1-u-v]) * altitude[:, :, None, :]).amin(0)
    coverage = (torch.sigmoid(signed/smoothing)*front).amax(-1)
    return coverage, nearest


def mesh_for_scene(entity, frame):
    state = entity['deformation']
    if 'route' in state:
        return mesh_at_time(entity,state['route']['times_s'][frame])
    pose = np.asarray(entity['entity_to_world'][frame])
    points = np.asarray(state['controls'][frame])
    basis, derivative = sampling_basis(len(points))
    vertices = swept_vertices(*(torch.as_tensor(value, dtype=torch.float64) for value in (
        points[None], [state['section_reference'][frame]], section_dimensions(state), basis, derivative)))
    return vertices[0].numpy() @ pose[:3,:3].T + pose[:3,3], mesh_faces(len(basis))


def mesh_at_time(entity, time):
    """Evaluate corridor geometry at a fractional time along its continuous route."""
    from .route_corridor import evaluate_sweep
    state = entity['deformation']
    control_count = len(state['controls'][0])
    points = evaluate_sweep(state['route'],time,control_count)
    basis, derivative = sampling_basis(control_count)
    vertices = swept_vertices(*(torch.as_tensor(value,dtype=torch.float64) for value in
        (points[None], [state['ground_normal']], section_dimensions(state), basis, derivative)))
    return vertices[0].numpy(), mesh_faces(len(basis))
