"""A finite static surface shared by the renderer and contact solver."""
import numpy as np
from scipy.spatial import Delaunay, cKDTree


def fit_mesh(points, up, right, *, detail=None, boundaries=(), report=None):
    """Fuse visible samples in a gravity-aligned frame into a coarse height mesh."""
    if len(points) < 3:
        raise ValueError('Terrain needs at least three finite depth samples')
    if detail is not None and len(detail):
        points = np.concatenate([points, detail])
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
    fine = step / 3
    boundary_points, boundary_normals = [], []
    for boundary in boundaries:
        line = (boundary['points'] - origin) @ basis
        normal = boundary['inward'] @ basis[:, :2]
        distance = np.r_[0., np.linalg.norm(np.diff(line[:, :2], axis=0), axis=1).cumsum()]
        if distance[-1] < fine:
            continue
        sample = np.linspace(0., distance[-1], max(3, round(distance[-1] / (fine / 2)) + 1))
        boundary_points.extend(np.column_stack([np.interp(sample, distance, axis) for axis in line.T]))
        boundary_normals.extend(np.column_stack([np.interp(sample, distance, axis) for axis in normal.T]))
    if boundary_points:
        boundary_points = np.asarray(boundary_points)
        boundary_normals = np.asarray(boundary_normals)
        ref = cKDTree(horizontal)
        distances, nearest = ref.query(boundary_points[:, :2], k=min(len(horizontal), 8))
        nearby_z = np.median(local[nearest, 2], axis=1)
        norm = np.linalg.norm(boundary_normals, axis=1)
        valid = (distances[:, 0] <= fine) & (abs(nearby_z - boundary_points[:, 2]) <= fine) & (norm > 1e-8)
        boundary_points = boundary_points[valid]
        boundary_normals = boundary_normals[valid] / norm[valid, None]
    boundary_tree = cKDTree(boundary_points[:, :2]) if len(boundary_points) else None
    cells = np.floor(horizontal/step).astype(int)
    occupied, ids = np.unique(cells, axis=0, return_inverse=True)
    vertices = []
    occupancy = {tuple(cell) for cell in occupied}
    detail_tree = cKDTree((detail-origin) @ basis[:, :2]) if detail is not None and len(detail) else None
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
    if detail_tree is not None or boundary_tree is not None:
        near_detail = np.zeros(len(horizontal), bool)
        if detail_tree is not None:
            near_detail |= detail_tree.query(horizontal)[0] <= fine
        if boundary_tree is not None:
            near_detail |= boundary_tree.query(horizontal)[0] <= fine * 2
        cells = np.floor(horizontal[near_detail] / fine).astype(int)
        samples = local[near_detail]
        _, inverse = np.unique(cells, axis=0, return_inverse=True)
        order = np.argsort(inverse)
        for group in np.split(order, np.flatnonzero(np.diff(inverse[order])) + 1):
            if len(group):
                vertices.append(np.median(samples[group], axis=0))
    # Keep the witnessed crease samples as mesh vertices.
    vertices = np.unique(np.asarray(vertices), axis=0)
    fixed = np.zeros(len(vertices), bool)
    if boundary_tree is not None:
        keep = boundary_tree.query(vertices[:, :2])[0] > fine / 10
        vertices = np.vstack([vertices[keep], boundary_points])
        fixed = np.arange(len(vertices)) >= keep.sum()
    # Estimate local slope from the pooled cloud, downweighting height outliers.
    tree = cKDTree(horizontal)
    for i, point in enumerate(vertices):
        if fixed[i]:
            continue
        bandwidth = step
        if detail_tree is not None and detail_tree.query(point[:2])[0] < step/2:
            bandwidth = fine
        edge_distance, edge = boundary_tree.query(point[:2]) if boundary_tree is not None else (np.inf, None)
        if edge_distance < fine * 2:
            bandwidth = fine
        nearby = tree.query_ball_point(point[:2], bandwidth*1.55)
        if len(nearby) < 8:
            continue
        delta = horizontal[nearby] - point[:2]
        design = np.c_[np.ones(len(delta)), delta/bandwidth]
        heights = local[nearby, 2]
        weights = np.exp(-np.square(delta/bandwidth).sum(axis=1))
        if edge_distance < fine * 2:
            normal = boundary_normals[edge]
            offset = (point[:2] - boundary_points[edge, :2]) @ normal
            if abs(offset) > fine / 10:
                opposite = (offset + delta @ normal) * offset < 0
                if np.count_nonzero(~opposite) >= 8:
                    weights[opposite] *= .15
        for _ in range(3):
            root = np.sqrt(weights)
            coeff = np.linalg.lstsq(design*root[:, None], heights*root, rcond=None)[0]
            deviation = np.abs(heights - design@coeff)
            weights *= np.minimum(1., (np.median(deviation)*1.5+bandwidth*.015)/np.maximum(deviation, 1e-9))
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
    if report is not None:
        report['boundary_vertices'] = np.flatnonzero(fixed[used]).tolist()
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
    boundary = part.get('boundary_vertices', [])
    if (not isinstance(boundary, list) or any(type(i) is not int or not 0 <= i < len(vertices) for i in boundary)
            or boundary != sorted(set(boundary))):
        raise ValueError('Terrain boundary vertices must be unique mesh indices')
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


def fit_support_heights(vertices, faces, anchors, weights, typical_step=None, *, smooth_radius=None,
                        boundary_vertices=()):
    """Fit contact heights with a displacement field on the existing footprint."""
    from scipy.optimize import least_squares
    from scipy.sparse import coo_matrix, eye, vstack

    triangles = vertices[faces]
    offset = anchors[:, None, :2] - triangles[None, :, 0, :2]
    edge = triangles[:, 1:, :2] - triangles[:, :1, :2]
    axes = np.linalg.inv(edge.transpose(0, 2, 1))
    xy = np.einsum('fij,afj->afi', axes, offset)
    uvw = np.concatenate([1-xy.sum(-1, keepdims=True), xy], axis=-1)
    scores = uvw.min(-1)
    facet = scores.argmax(-1)
    rows = np.arange(len(anchors))
    inside = scores[rows, facet] >= -1e-6
    barycentric = uvw[rows, facet]
    gap = anchors[:, 2] - np.sum(barycentric*triangles[facet, :, 2], axis=1)
    edges = np.unique(np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
    if typical_step is None:
        typical_step = np.median(np.linalg.norm(vertices[edges[:, 0], :2]-vertices[edges[:, 1], :2], axis=-1))
    tolerance = typical_step if smooth_radius is None else smooth_radius
    accepted = inside & (np.abs(gap) <= tolerance * 1.5)
    report = dict(contacts=len(anchors), within_footprint=int(inside.sum()), used=int(accepted.sum()),
                  preserved_boundary_vertices=len(boundary_vertices))
    free = np.ones(len(vertices), bool)
    free[list(boundary_vertices)] = False
    if not accepted.any() or not free.any():
        return vertices.copy(), report
    contacts = coo_matrix((barycentric[accepted].ravel(),
                          (np.repeat(np.arange(accepted.sum()), 3), faces[facet[accepted]].ravel())),
                         shape=(accepted.sum(), len(vertices))).tocsr()
    contact_weight = weights[accepted]
    if smooth_radius is None:
        ridge = coo_matrix((np.tile([-.42, .42], len(edges)),
                            (np.repeat(np.arange(len(edges)), 2), edges.ravel())),
                           shape=(len(edges), len(vertices)))
        system = vstack([contacts.multiply(contact_weight[:, None]), ridge, eye(len(vertices))*.24], format='csr')
        target = np.r_[gap[accepted]*contact_weight, np.zeros(len(edges)+len(vertices))]
        system = system[:, free]
        delta = np.zeros(len(vertices))
        delta[free] = least_squares(lambda v: system@v-target, np.zeros(free.sum()), jac=lambda _: system.copy(),
                                    loss='soft_l1', f_scale=typical_step*.18,
                                    bounds=(-.6*typical_step, .6*typical_step), max_nfev=25).x
    else:
        # Bound displacement independently of tessellation. A compact basis gives
        # nearby contacts a shared adjustment and limits its effect on other areas.
        centers = anchors[accepted, :2]
        distance = np.linalg.norm(vertices[:, None, :2] - centers[None], axis=-1)
        fraction = np.clip(distance/smooth_radius, 0., 1.)
        field = (1-fraction)**4 * (1+4*fraction)
        field /= np.maximum(1., field.sum(axis=1, keepdims=True))
        field[~free] = 0.
        projected = (contacts @ field)*contact_weight[:, None]
        damping = np.eye(len(centers))*.10
        system = np.concatenate([projected, damping])
        target = np.r_[gap[accepted]*contact_weight, np.zeros(len(centers))]
        fit = least_squares(lambda c: system@c-target, np.zeros(len(centers)), jac=lambda _: system.copy(),
                            loss='soft_l1', f_scale=smooth_radius*.20,
                            bounds=(-.65*smooth_radius,.65*smooth_radius))
        delta = field@fit.x
    result = vertices.copy()
    result[:, 2] += delta
    residual = gap[inside] - np.sum(barycentric[inside]*delta[faces[facet[inside]]], axis=1)
    report.update(median_abs_height_gap_before=float(np.median(np.abs(gap[inside]))),
                  median_abs_height_gap_after=float(np.median(np.abs(residual))),
                  max_height_adjustment=float(np.max(np.abs(delta))))
    return result, report


def has_independent_rigid_pose(entity):
    initialization = entity.get('initialization', {})
    return entity['motion'] == 'rigid' and (
        initialization.get('rigid_pose_source') == 'object_sfm'
        or bool(initialization.get('spatial_lift', {}).get('rigid_pose')))


def observed_supports(scene, groups, bundle=None):
    """Collect observed, named contacts with fixed post-visibility rigid poses."""
    entities = {e['id']: e for e in scene['entities']}
    contacts = {}
    surfaces = {}
    for group in groups:
        for phase in group['phases']:
            for rel in phase['relations']:
                if rel['kind'] != 'supported_by' or rel['basis'] != 'observed':
                    continue
                subject = entities[rel['subject']]
                support = entities[rel['object']]
                target = next((part for part in support['parts'] if part['id'] == rel['object_part']), None)
                if not target or target['kind'] != 'terrain' or not has_independent_rigid_pose(subject):
                    continue
                part = next(part for part in subject['parts'] if part['id'] == rel['subject_part'])
                matrix = np.asarray(part['canonical_to_entity'])
                anchors = np.asarray(rel.get('subject_anchors', [rel.get('subject_anchor')]))
                frame_indices = np.asarray(rel['evidence_frames'])
                visible = np.asarray(subject['renderable']) & np.asarray(support['renderable'])
                frame_indices = frame_indices[visible[frame_indices]]
                if not len(frame_indices):
                    continue
                poses = np.asarray(subject['entity_to_world'])[frame_indices]
                origin = np.asarray(support['entity_to_world'][0])
                key = support['id'], target['id']
                local = np.broadcast_to(anchors, (len(frame_indices), *anchors.shape)).copy()
                if bundle is not None and rel.get('contact_patch') and part['kind'] == 'box':
                    import torch
                    from .event_review import surface_contact_check

                    if key not in surfaces:
                        vertices, faces = validate_mesh(target)
                        surfaces[key] = contact_triangles(torch.from_numpy(vertices), torch.from_numpy(faces))
                    witnesses = {row['frame']: row['uv'] for row in rel['source_contacts']}
                    image_wh = np.asarray(bundle['depth'].shape[:0:-1])
                    surface = dict(kind='cage', canonical_to_world=origin)
                    for index, t in enumerate(frame_indices):
                        if t not in witnesses:
                            continue
                        actor = dict(kind='box', canonical_to_world=poses[index] @ matrix)
                        source = witnesses[t], bundle['c2w'][t], bundle['K'][t], image_wh
                        verdict = surface_contact_check(actor, surface, anchors, triangles=surfaces[key],
                                                        source=source, patch=rel['contact_patch'])
                        local[index, 0] = verdict.get('selected_contact_anchor', anchors[0])
                transform = poses @ matrix
                world = local @ np.swapaxes(transform[:, :3, :3], 1, 2) + transform[:, None, :3, 3]
                samples = ((world-origin[:3, 3]) @ origin[:3, :3]).reshape(-1, 3)
                contacts.setdefault(key, []).append(samples)
    return contacts


def refine_support_surfaces(scene_path, groups, out, *, spatial=None):
    from .scene import load_scene, validate_scene
    from .storage import new_run, reference, verify, write_json

    scene, _, bundle = load_scene(scene_path)
    contacts = observed_supports(scene, groups, bundle)
    report = []
    for entity in scene['entities']:
        for part in entity['parts']:
            samples = contacts.get((entity['id'], part['id']))
            if samples is None:
                continue
            anchors = np.concatenate(samples)
            vertices, faces = validate_mesh(part)
            fitted, stats = fit_support_heights(vertices, faces, anchors, np.ones(len(anchors)),
                                               smooth_radius=part.get('support_radius'),
                                               boundary_vertices=part.get('boundary_vertices', ()))
            part['vertices'] = fitted.tolist()
            report.append(dict(entity=entity['id'], part=part['id'], **stats))
    pose_trials = []
    if report and spatial and scene.get('source_masks'):
        from .terrain_pose import refine_terrain_poses

        with np.load(verify(scene['source_masks']), allow_pickle=False) as archive:
            masks = dict(zip(archive['ids'].tolist(), archive['masks']))
        pose_trials = refine_terrain_poses(scene, bundle, groups, spatial, masks)
    validate_scene(scene, len(bundle['depth']))
    output = new_run(out)
    write_json(output/'scene.json', scene)
    write_json(output/'support_surface_report.json', dict(input_scene=reference(scene_path), surfaces=report, pose_trials=pose_trials))
    return output/'scene.json'
