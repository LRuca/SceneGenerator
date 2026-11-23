"""A finite static surface shared by the renderer and contact solver."""
import numpy as np
from scipy.spatial import Delaunay, cKDTree


def fit_mesh(points, up, right):
    """Fuse visible samples in a gravity-aligned frame into a coarse height mesh."""
    if len(points) < 3:
        raise ValueError('Terrain needs at least three finite depth samples')
    origin = np.median(points, axis=0)
    right = right - (right @ up)*up
    right /= np.linalg.norm(right)
    basis = np.stack([right, np.cross(up, right), up], axis=1)
    local = (points-origin) @ basis
    horizontal = local[:, :2]
    step = np.linalg.norm(np.percentile(horizontal, 97, axis=0)
                          - np.percentile(horizontal, 3, axis=0))/15
    if step <= 1e-8:
        raise ValueError('Terrain samples need a finite footprint')
    cells = np.floor(horizontal/step).astype(int)
    occupied, ids = np.unique(cells, axis=0, return_inverse=True)
    vertices = []
    occupancy = {tuple(cell) for cell in occupied}
    for i, cell in enumerate(occupied):
        samples = local[ids == i]
        vertices.append(np.median(samples, axis=0))
        # Keep observed outer edges near the crop and road shoulder rather than
        # moving all border vertices half a cell into the region.
        for direction in ([1,0], [-1,0], [0,1], [0,-1]):
            if len(samples) < 5 or tuple(cell + direction) in occupancy:
                continue
            coordinate = samples[:, :2] @ direction
            edge = samples[coordinate >= np.quantile(coordinate, .88)]
            vertices.append(np.median(edge, axis=0))
    vertices = np.unique(np.array(vertices), axis=0)
    # Estimate local slope from the pooled cloud, downweighting height outliers.
    tree = cKDTree(horizontal)
    for i, point in enumerate(vertices):
        nearby = tree.query_ball_point(point[:2], step*1.55)
        if len(nearby) < 8:
            continue
        delta = horizontal[nearby] - point[:2]
        design = np.c_[np.ones(len(delta)), delta/step]
        heights = local[nearby, 2]
        weights = np.exp(-np.square(delta/step).sum(axis=1))
        for _ in range(3):
            root = np.sqrt(weights)
            coeff = np.linalg.lstsq(design*root[:, None], heights*root, rcond=None)[0]
            deviation = np.abs(heights - design@coeff)
            weights *= np.minimum(1., (np.median(deviation)*1.5+step*.015)/np.maximum(deviation, 1e-9))
        vertices[i, 2] = coeff[0]
    if len(vertices) < 3 or np.linalg.matrix_rank(vertices[:, :2] - vertices[0, :2]) < 2:
        raise ValueError('Terrain needs depth coverage across a two-dimensional footprint')
    faces = Delaunay(vertices[:, :2]).simplices
    triangles = vertices[faces, :2]
    edges = np.linalg.norm(triangles - np.roll(triangles, 1, axis=1), axis=-1)
    faces = faces[(edges.max(axis=1) <= step*2.45) & (np.linalg.det(triangles[:,1:] - triangles[:,:1]) > step**2*1e-6)]
    if not len(faces):
        raise ValueError('Terrain samples do not establish a connected surface patch')
    used, remapped = np.unique(faces, return_inverse=True)
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = basis, origin
    return pose, vertices[used], remapped.reshape(-1, 3)


def validate_mesh(part):
    vertices = np.asarray(part['vertices'], float)
    faces = np.asarray(part['faces'])
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all()
            or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
            or faces.dtype.kind not in 'iu' or faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError('Invalid terrain mesh')
    triangle = vertices[faces, :2]
    if np.any(np.linalg.det(triangle[:, 1:] - triangle[:, :1]) <= 1e-12):
        raise ValueError('Terrain faces must be nondegenerate and face up')
    return vertices, faces


def contact_triangles(vertices, faces):
    """Precompute the footprint barycentrics and normalized face planes."""
    import torch
    triangles = vertices[faces]
    edges = triangles[:, 1:] - triangles[:, :1]
    inv = torch.linalg.inv(edges[..., :2].transpose(1, 2))
    normal = torch.nn.functional.normalize(torch.linalg.cross(edges[:, 0], edges[:, 1]), dim=-1)
    lengths = (triangles[..., :2] - triangles[..., :2].roll(1, 1)).norm(dim=-1)
    altitude = (torch.linalg.det(edges[..., :2]).abs()[:, None]
                / lengths[:, [2, 0, 1]])
    return triangles, inv, normal, altitude


def surface_contact(local, triangles):
    """Signed normal gap and footprint overflow on the selected local facet."""
    import torch
    vertices, inv, normal, altitude = triangles
    offset = local[..., None, :] - vertices[:, 0]
    xy = torch.einsum('fij,...fj->...fi', inv, offset[..., :2])
    barycentric = torch.cat([1-xy.sum(-1, keepdim=True), xy], dim=-1)
    edge_distance = (barycentric*altitude).amin(-1)
    best = edge_distance.argmax(-1, keepdim=True)
    overflow = (-edge_distance.gather(-1, best).squeeze(-1)).clamp_min(0.)
    gap = (offset*normal).sum(-1).gather(-1, best).squeeze(-1)
    return gap, overflow
