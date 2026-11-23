"""Fit progress along an existing sweep route using reviewed instance masks."""
import copy
import time

import cv2
import numpy as np
import torch

from .geometry import render_parts, scene_parts
from .route_corridor import sweep_controls
from .scene import load_observations, load_scene, validate_scene
from .spline_box import mesh_faces, section_dimensions
from .spline_joint import sampling_basis, swept_vertices
from .storage import new_run, read_json, reference, verify, write_json


def ordered_progress(cost, grid, initial, times, length):
    """Minimize image error and changes to speed with one monotone sequence."""
    candidates = grid[None, :] - grid[:, None]
    speed = np.diff(initial) / np.diff(times)
    score = cost[0].copy()
    parents = []
    for frame, step in enumerate(np.diff(initial), 1):
        interval = times[frame] - times[frame - 1]
        scale = max(length * .12, float(np.median(speed)) * interval)
        transition = .04 * ((candidates - step) / scale) ** 2
        transition[candidates < 0] = np.inf
        choices = score[:, None] + transition
        parents.append(choices.argmin(axis=0))
        score = choices.min(axis=0)
    end = int(score.argmin())
    if not np.isfinite(score[end]):
        return initial.copy()
    best = [end]
    for parent in reversed(parents):
        best.append(int(parent[best[-1]]))
    return grid[best[::-1]]


def lock_frames(report, entity, initial, cost, grid, active):
    """Retain witnessed occlusion and the ordering of established crossings."""
    protected = {
        row['frame']
        for relation in report['local_occlusion']
        if relation.get('require_overlap') and entity in (relation['subject'], relation['object'])
        for row in relation['after']
        if row['rays'] and row['pair_overlap'] == row['rays'] and row['wrong_order'] == 0
    }
    for entry in report['passage_events']['after']:
        event = entry['event']
        if event['subject'] != entity:
            continue
        protected.update(row['frame'] for row in entry['path_sides'] if row['signed_distance'] > 0)
        for crossing, hits in zip(event['crossings'], entry['crossings']):
            if len(hits) != 1 or hits[0]['side_matches'] is False:
                continue
            before, after = crossing['frames']
            threshold = np.interp(hits[0]['frame'], np.arange(len(initial)), initial)
            # Keep the original value feasible when a crossing lands exactly on an endpoint.
            cost[before, grid > max(initial[before], threshold)] = np.inf
            cost[after, grid < min(initial[after], threshold)] = np.inf
    protected.update(np.flatnonzero(~active).tolist())
    for frame in protected:
        cost[frame, grid != initial[frame]] = np.inf
    return sorted(protected)


def meshes(entity, progress):
    state = entity['deformation']
    route = state['route']
    path = torch.tensor(route['points'], dtype=torch.float64)
    arc = torch.cat((path.new_zeros(1), path.diff(dim=0).norm(dim=-1).cumsum(0)))
    centers = sweep_controls(path, arc, path.new_tensor(progress), route['length'],
                             len(state['controls'][0]))
    basis, derivative = sampling_basis(centers.shape[1])
    vertices = swept_vertices(centers, path.new_tensor(state['ground_normal']).expand(len(centers), 3),
                              path.new_tensor(section_dimensions(state)), path.new_tensor(basis),
                              path.new_tensor(derivative))
    return centers.numpy(), vertices.numpy(), mesh_faces(len(basis))


def image_costs(scene, bundle, entity, mask, vertices, faces):
    """Score coarse amodal occupancy and exclude known occluders from the comparison."""
    width = 160
    h, w = mask.shape[1:]
    height = round(h * width / w)
    transform = np.array([[width/w, 0, (width/w-1)/2], [0, height/h, (height/h-1)/2], [0, 0, 1]])
    costs = np.zeros((len(mask), len(vertices)))
    for frame, source in enumerate(mask):
        if not source.any():
            continue
        expected = cv2.resize(source.astype('uint8'), (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)
        if not expected.any():
            continue
        camera = bundle['c2w'][frame]
        intrinsics = transform @ bundle['K'][frame]
        blockers = [p for p in scene_parts(scene, frame) if p['entity_id'] != entity]
        depth, _ = render_parts(blockers, intrinsics, camera, height, width)
        camera_points = (vertices - camera[:3, 3]) @ camera[:3, :3]
        uv = camera_points @ intrinsics.T
        uv = (uv[..., :2] / uv[..., 2:].clip(1e-4)).clip(-4*width, 4*width).round().astype('int32')
        for index, points in enumerate(uv):
            if (camera_points[index, :, 2] <= 0).any():
                costs[frame, index] = 2.
                continue
            image = np.zeros((height, width), dtype='uint8')
            for face in points[faces]:
                cv2.fillConvexPoly(image, face, 1)
            # Keep measured foreground pixels. Elsewhere discount ambiguous
            # pixels where a modeled occluder may hide the proxy.
            front = depth < camera_points[index, :, 2].min()
            predicted = image.astype(bool) & (~front | expected)
            intersection = (predicted & expected).sum()
            costs[frame, index] = (1 - intersection / (predicted | expected).sum()
                                   + .25 * abs(predicted.sum() - expected.sum()) / expected.sum())
    return costs


def update_progress(entity, progress):
    state = entity['deformation']
    state['route']['progress'] = progress.tolist()
    centers, _, _ = meshes(entity, progress)
    poses = np.asarray(entity['entity_to_world']).copy()
    poses[:, :3, 3] = centers[:, centers.shape[1]//2]
    entity['entity_to_world'] = poses.tolist()
    state['controls'] = ((centers - poses[:, None, :3, 3]) @ poses[:, :3, :3]).tolist()


def refine(scene_path, interaction_report, out):
    start = time.monotonic()
    scene, _, bundle = load_scene(scene_path)
    report = read_json(interaction_report)
    if report['output_scene'] != reference(scene_path):
        raise ValueError('Corridor retiming needs the report for this fitted scene')
    _, _, _, _, masks, ids = load_observations(*(verify(scene[key]) for key in
                                                ('geometry_manifest', 'hypothesis', 'masks_manifest')))
    result = copy.deepcopy(scene)
    diagnostics = {}
    for entity in result['entities']:
        eid = entity['id']
        route = entity.get('deformation', {}).get('route')
        if not route or eid not in ids:
            continue
        initial = np.asarray(route['progress'])
        times = np.asarray(route['times_s'])
        length = route['length']
        mask = masks[ids.index(eid)]
        active = np.asarray(entity.get('exists', entity['renderable'])) & mask.any(axis=(1, 2))
        if active.sum() < 2:
            continue
        # Keep the original trajectory in the search and remain within its
        # swept extent. The continuous route can be sampled at new times.
        grid = np.unique(np.r_[np.linspace(initial[0], initial[-1], 160), initial])
        _, vertices, faces = meshes(entity, grid)
        costs = image_costs(result, bundle, eid, mask & active[:, None, None], vertices, faces)
        costs += .06 * ((grid - initial[:, None]) / length) ** 2
        protected = lock_frames(report, eid, initial, costs, grid, active)
        progress = ordered_progress(costs, grid, initial, times, length)
        update_progress(entity, progress)
        diagnostics[eid] = dict(protected_frames=protected, progress_before=initial.tolist(),
                                progress_after=progress.tolist(), mask_frames=np.flatnonzero(active).tolist())
    validate_scene(result, len(bundle['times_s']))
    output = new_run(out)
    write_json(output/'scene.json', result)
    write_json(output/'report.json', dict(input_scene=reference(scene_path),
        interaction_report=reference(interaction_report), producer=reference(__file__),
        entities=diagnostics, seconds=time.monotonic()-start, metrics_role='advisory_only'))
    return output/'scene.json'
