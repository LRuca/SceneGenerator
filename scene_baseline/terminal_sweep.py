"""Recover source-supported trailing shape after a shared sweep reaches a frame edge."""
from copy import deepcopy

import cv2
import numpy as np
import torch

from .continuous_crop import EDGES, edge_coordinates, project_points, visible_crop
from .event_review import review
from .geometry import render_parts, scene_parts
from .passage_events import swept_segment_depth
from .route_corridor import evaluate_sweep
from .scene import load_observations, load_scene, validate_scene
from .spline_box import mesh_faces, section_dimensions
from .spline_joint import sampling_basis, swept_vertices
from .storage import new_run, read_json, reference, verify, write_json


def tip_target(mask, edge):
    pixels = np.argwhere(mask)[:, ::-1]
    if len(pixels) < 12:
        return None
    h, w = mask.shape
    uv = (pixels + .5) / [w, h]
    inward = edge_coordinates(uv, edge)
    fringe = uv[inward >= np.quantile(inward, .92)]
    if len(fringe) < 4:
        return None
    axis, reverse = EDGES[edge]
    target = np.median(fringe, axis=0)
    reach = np.quantile(inward, .98)
    target[axis] = 1.-reach if reverse else reach
    return target


def lift_tip(target, depth, frame, bundle, shape):
    h, w = shape
    pixel = target * [w, h] - .5
    ray = np.linalg.solve(bundle['K'][frame], [*pixel, 1.])
    camera = bundle['c2w'][frame]
    return camera[:3, 3] + depth * (camera[:3, :3] @ ray)


def proposals(end, target, depth, frame, bundle, shape, length):
    rows = [(np.zeros(3), 1.)]
    for ratio in (.8, 1., 1.2):
        goal = lift_tip(target, depth * ratio, frame, bundle, shape)
        for fraction in (.4, .7, 1.):
            delta = (goal-end)*fraction
            if np.linalg.norm(delta) > length:
                continue
            for taper in (.22, .42, .65, .85):
                rows.append((delta, taper))
    return rows


def make_meshes(points, state, offsets, taper):
    basis, derivative = sampling_basis(len(points))
    offsets, taper, basis, derivative = [torch.as_tensor(v, dtype=torch.float64)
                                          for v in (offsets, taper, basis, derivative)]
    poses = torch.as_tensor(points[None], dtype=torch.float64).expand(len(offsets), -1, -1)
    up = poses.new_tensor(state['ground_normal']).expand(len(poses), 3)
    section = poses.new_tensor(section_dimensions(state))
    vertices = swept_vertices(poses, up, section, basis, derivative,
                              terminal=(offsets, taper, state['route'].get('station_sign', 1)))
    return vertices.numpy(), mesh_faces(len(basis))


def silhouette_cost(vertices, faces, bundle, frame, mask, edge, source_extent, occluders, allowed):
    width = 160
    h, w = mask.shape
    height = max(1, round(width*h/w))
    expected = cv2.resize(mask.astype('uint8'), (width, height), interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
    costs = np.full(len(vertices), np.inf)
    matches = np.zeros(len(vertices), bool)
    if not expected.any():
        return costs, matches
    transform = np.array([[width/w, 0, (width/w-1)/2], [0, height/h, (height/h-1)/2], [0,0,1]])
    K = transform @ bundle['K'][frame]
    camera = bundle['c2w'][frame]
    background, _ = render_parts(occluders, K, camera, height, width)
    uv, depth = project_points(bundle, vertices, frame)
    bounds = edge_coordinates(uv, edge)
    dimension = (width, height)[EDGES[edge][0]]
    for index in np.flatnonzero(allowed):
        if (depth[index] <= 0).any() or bounds[index].min() > 2/dimension:
            continue
        part = dict(kind='cage', vertices=vertices[index], faces=faces)
        z, _ = render_parts([part], K, camera, height, width)
        predicted = z < background
        extent, matches[index] = visible_crop(predicted, edge, source_extent)
        if extent is not None:
            overlap = (predicted & expected).sum()
            union = (predicted | expected).sum()
            costs[index] = 1.-overlap/union + 2.*abs(extent-source_extent)
    return costs, matches


def choose_profiles(candidates, length):
    """Select a coherent sequence while preserving the original as a candidate."""
    parents = []
    scores = candidates[0][2].copy()
    for (prior, prior_taper, _), (offsets, taper, cost) in zip(candidates, candidates[1:]):
        transition = .16*np.linalg.norm(prior[:, None]-offsets[None], axis=2)/length
        transition += .08*abs(prior_taper[:, None]-taper[None])
        trial = scores[:, None]+transition
        parents.append(trial.argmin(axis=0))
        scores = trial.min(axis=0)+cost
    selected = [int(scores.argmin())]
    for row in reversed(parents):
        selected.append(int(row[selected[-1]]))
    return selected[::-1]


def static_solids(scene, groups, eid):
    related = {rel[k] for group in groups for phase in group['phases']
               for rel in phase.get('relations', ()) if eid in (rel['subject'], rel['object'])
               and rel['kind'] == 'occludes' for k in ('subject', 'object') if rel[k] != eid}
    static = {e['id'] for e in scene['entities'] if e['motion'] == 'static'} & related
    return [part for part in scene_parts(scene, 0)
            if part['entity_id'] in static and part['kind'] in ('box', 'sphere', 'cylinder')]


def collision_cost(candidates, faces, solids):
    if not solids:
        return np.zeros(len(candidates))
    edges = np.unique(np.sort(np.concatenate([faces[:, [0,1]], faces[:, [1,2]], faces[:, [0,2]]]), axis=1), axis=0)
    mesh = torch.as_tensor(candidates, dtype=torch.float64)
    maximum = np.zeros(len(mesh))
    for part in solids:
        inverse = np.linalg.inv(part['canonical_to_world'])
        local = mesh @ mesh.new_tensor(inverse[:3, :3].T) + mesh.new_tensor(inverse[:3, 3])
        depth = swept_segment_depth(local[:, edges[:, 0]], local[:, edges[:, 1]], part['kind'])
        peak = depth.amax(dim=1).numpy()
        maximum = np.maximum(maximum, peak)
    return maximum


def fit_profile(scene, entity, bundle, spans, masks, groups):
    state = entity['deformation']
    route = state['route']
    length = route['length']
    sign = route.get('station_sign', 1)
    offsets = np.zeros((len(masks), 3))
    taper = np.ones(len(masks))
    evidence = []
    solids = static_solids(scene, groups, entity['id'])
    for span in spans:
        if span['direction'] != 'exit':
            continue
        edge = span['side']
        candidates, frames, validation = [], [], []
        for sample in span['samples']:
            t = sample['frame']
            points = evaluate_sweep(route, route['times_s'][t], len(state['controls'][0])).numpy()
            uv, depth = project_points(bundle, points, t)
            endpoint = -1 if sign < 0 else 0
            leading = 0 if endpoint == -1 else -1
            target = tip_target(masks[t], edge)
            end = points[endpoint]
            options = [(np.zeros(3), 1.)]
            if (target is not None and depth[endpoint] > 0 and edge_coordinates(uv[leading], edge) < 0
                    and edge_coordinates(uv[endpoint], edge) > edge_coordinates(uv[leading], edge)):
                options = proposals(end, target, depth[endpoint], t, bundle, masks[t].shape, length)
            delta, widths = np.asarray([v[0] for v in options]), np.asarray([v[1] for v in options])
            meshes, faces = make_meshes(points, state, delta, widths)
            penetration = collision_cost(meshes, faces, solids)
            allowed = penetration <= penetration[0]+.015
            occluders = [part for part in scene_parts(scene, t) if part['entity_id'] != entity['id']]
            costs, matches = silhouette_cost(meshes, faces, bundle, t, masks[t], edge,
                                             sample['inward_extent'], occluders, allowed)
            costs += .12*np.linalg.norm(delta, axis=1)/length + .05*(1.-widths)
            if not np.isfinite(costs[0]):
                costs[0] = 3.
            validation.append((costs.copy(), matches))
            if matches.any():
                costs[~matches] = np.inf
            candidates.append((delta, widths, costs))
            frames.append(t)
        if not candidates:
            continue
        chosen = choose_profiles(candidates, length)
        for t, (delta, widths, _), (costs, matches), j in zip(frames, candidates, validation, chosen):
            offsets[t], taper[t] = delta[j], widths[j]
            evidence.append(dict(frame=t, unchanged_score=float(costs[0]), selected_score=float(costs[j]),
                                 unchanged_matches=bool(matches[0]), selected_matches=bool(matches[j])))
    if np.all(taper == 1.):
        return None, evidence
    return dict(offsets=offsets.tolist(), taper=taper.tolist()), evidence


def observed_success(events):
    """Identify already reproduced source constraints for before/after comparison."""
    successes = set()
    for index, row in enumerate(events):
        event = row['event']
        if row['kind'] == 'passage':
            for j, item in enumerate(row['crossings']):
                if item.get('side_at_witness') or any(hit['side_matches'] is not False and
                        hit.get('clearance_radii', 0.) >= -.05 for hit in item['hits']):
                    successes.add((index, j))
        if row['kind'] == 'continuous_crop':
            successes.update((index, f['frame']) for f in row['frames'] if f['matches'])
        if row['kind'] == 'occludes' and event.get('enforce_local_order'):
            successes.update((index, f['frame']) for f in row['frames']
                             if f.get('source_region_overlap', 0) and f['source_region_subject_in_front']*2 >
                             f['source_region_overlap'])
    return successes


def refine(scene_path, groups, spatial, out):
    """Select a trailing-shape candidate only after replaying source constraints."""
    crops = {e['id']: e['continuous_crop_spans'] for e in spatial.get('entities', [])
             if e.get('continuous_crop_spans')}
    if not crops:
        return scene_path
    scene, _, bundle = load_scene(scene_path)
    supported = {entity['id'] for entity in scene['entities'] if entity['id'] in crops
                 and entity.get('deformation', {}).get('route') and
                 any(span['direction'] == 'exit' for span in crops[entity['id']])}
    if not supported:
        return scene_path
    _, _, _, _, masks, ids = load_observations(*(verify(scene[k]) for k in
                                                ('geometry_manifest', 'hypothesis', 'masks_manifest')))
    trial = deepcopy(scene)
    diagnostics = {}
    for entity in trial['entities']:
        eid = entity['id']
        if eid not in supported or eid not in ids:
            continue
        profile, rows = fit_profile(scene, entity, bundle, crops[eid], masks[ids.index(eid)], groups)
        diagnostics[eid] = rows
        if profile is not None:
            entity['deformation']['route']['terminal_profile'] = profile
    folder = new_run(out)
    report = dict(input_scene=reference(scene_path), entities=diagnostics, applied=False)
    if trial == scene:
        write_json(folder/'report.json', report)
        return scene_path
    validate_scene(trial, len(bundle['times_s']))
    candidate = folder/'scene.json'
    write_json(candidate, trial)
    before, after = folder/'before.json', folder/'after.json'
    review(scene_path, groups, spatial, before, measure_occupancy=True)
    review(candidate, groups, spatial, after, measure_occupancy=True)
    baseline, updated = read_json(before), read_json(after)
    old, new = [observed_success(doc['events']) for doc in (baseline, updated)]
    iou_before, iou_after = (doc['source_occupancy_iou'] for doc in (baseline, updated))
    losses, gains = old-new, new-old
    improved = any(iou_after.get(eid, 0.) > iou_before.get(eid, 0.) + .002 for eid in supported)
    report.update(lost_checks=sorted(losses), added_checks=sorted(gains),
                  iou_before=iou_before, iou_after=iou_after,
                  applied=not losses and (bool(gains) or improved))
    write_json(folder/'report.json', report)
    return candidate if report['applied'] else scene_path
