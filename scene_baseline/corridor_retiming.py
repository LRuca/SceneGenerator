"""Fit progress along an existing sweep route using reviewed instance masks."""
import copy
import time

import cv2
import numpy as np
import torch

from .continuous_crop import crop_spans, projection_costs, visible_station_costs
from .geometry import primitive_depth
from .mesh_raster_v4 import intersect
from .route_corridor import sweep_controls
from .scene import load_observations, load_scene, validate_scene
from .spline_box import mesh_faces, section_dimensions
from .spline_joint import sampling_basis, swept_vertices
from .storage import new_run, read_json, reference, verify, write_json
from .structure_refinement import polygon_mask


def ordered_progress(cost, grid, initial, times, length, *, regularize_speed=False):
    """Minimize image error and changes to speed with one monotone sequence."""
    candidates = grid[None, :] - grid[:, None]
    speed = float(np.median(np.diff(initial) / np.diff(times)))
    score = cost[0].copy()
    parents = []
    for frame, step in enumerate(np.diff(initial), 1):
        interval = times[frame] - times[frame - 1]
        scale = max(length * .12, speed * interval)
        expected = speed*interval if regularize_speed else step
        transition = .04 * ((candidates - expected) / scale) ** 2
        transition[candidates < 0] = np.inf
        choices = score[:, None] + transition
        parents.append(choices.argmin(axis=0))
        score = cost[frame] + choices.min(axis=0)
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
        if entity in (relation['subject'], relation['object'])
        for row in relation['after']
        if row['pair_overlap'] and row['wrong_order'] == 0
        and (not relation.get('require_overlap') or row['pair_overlap'] == row['rays'])
    }
    for entry in report['passage_events']['after']:
        event = entry['event']
        if event['subject'] != entity:
            continue
        protected.update(row['frame'] for row in entry['path_sides'] if row['signed_distance'] > 0)
        for crossing, hits in zip(event['crossings'], entry['crossings']):
            if crossing.get('side_only') or len(hits) != 1 or hits[0]['side_matches'] is False:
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


def crossing_windows(scene, bundle, report, entity, vertices):
    """Build progress-grid constraints from named stations on the rendered sweep."""
    rings = vertices.reshape(len(vertices), -1, 4, 3).mean(axis=2)
    up = np.asarray(scene['ground_normal'])
    entities = {row['id']: row for row in scene['entities']}
    limits, sides = [], []
    landmarks = entity['deformation'].get('landmarks', {})
    for row in report['passage_events']['after']:
        event = row['event']
        if event['subject'] != entity['id']:
            continue
        obstacle = entities[event['object']]
        assembly = np.asarray(obstacle['entity_to_world'][0])
        part = next(p for p in obstacle['parts'] if p['id']==event['object_part'])
        position = (assembly @ np.asarray(part['canonical_to_entity']))[:3,3]
        forward = assembly[:3, 'xyz'.index(event['axis'][-1])].copy()
        forward -= (forward@up)*up
        if event['axis'].startswith('-'):
            forward *= -1
        for crossing in event['crossings']:
            if crossing.get('witness_strength', 0) < 2 or crossing.get('landmark') not in landmarks:
                continue
            name = crossing['landmark']
            station = landmarks[name]['station']*(rings.shape[1]-1)
            lo = int(station)
            points = (1.-station+lo)*rings[:,lo] + (station-lo)*rings[:,min(lo+1,rings.shape[1]-1)]
            first, last = crossing['frames']
            info = dict(obstacle=event['object'],part=event['object_part'],landmark=name,frames=[first,last])
            if crossing.get('side_only'):
                lateral = np.cross(up,forward)
                camera = bundle['c2w'][last,:3,3]
                sign = np.sign((camera-position) @ lateral)
                if event['side'] == 'far':
                    sign *= -1
                sides.append((last, (points-position) @ lateral * sign, info))
            else:
                limits.append((first,last,(points-position) @ forward,info))
    return limits, sides


def enforce_crossing_windows(costs, windows, sides=()):
    for first,last,along,_ in windows:
        costs[first,along > 0] = np.inf
        costs[last,along <= 0] = np.inf
    for frame, signed_side, _ in sides:
        costs[frame,signed_side <= 0] = np.inf
    return costs


def meshes(entity, progress):
    state = entity['deformation']
    route = state['route']
    path = torch.tensor(route['points'], dtype=torch.float64)
    arc = torch.cat((path.new_zeros(1), path.diff(dim=0).norm(dim=-1).cumsum(0)))
    centers = sweep_controls(path, arc, path.new_tensor(progress), route['length'],
                             len(state['controls'][0]), route.get('station_sign', 1))
    basis, derivative = sampling_basis(centers.shape[1])
    vertices = swept_vertices(centers, path.new_tensor(state['ground_normal']).expand(len(centers), 3),
                              path.new_tensor(section_dimensions(state)), path.new_tensor(basis),
                              path.new_tensor(derivative))
    return centers.numpy(), vertices.numpy(), mesh_faces(len(basis))


def image_costs(bundle, mask, vertices, faces):
    """Score projected coarse occupancy using the reviewed visible silhouette."""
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
            predicted = image.astype(bool)
            intersection = (predicted & expected).sum()
            costs[frame, index] = (1 - intersection / (predicted | expected).sum()
                                   + .25 * abs(predicted.sum() - expected.sum()) / expected.sum())
    return costs


def surface_witnesses(scene, bundle, entity, vertices, faces, groups, mask):
    """Compare a named surface and a static part on the source occlusion rays."""
    costs = np.zeros((len(mask), len(vertices)))
    counts = np.zeros(len(mask))
    allowed = np.ones_like(costs, dtype=bool)
    tables = []
    entities = {row['id']: row for row in scene['entities']}
    h, w = mask.shape[1:]
    width, height = min(w, 256), max(1, round(h * min(w, 256) / w))
    transform = np.array([[width/w, 0, (width/w-1)/2], [0, height/h, (height/h-1)/2], [0, 0, 1]])
    cameras = bundle['c2w']
    intrinsics = transform @ bundle['K']
    eid = entity['id']
    for group in groups:
        for phase in group['phases']:
            for relation in phase.get('relations', ()):
                if (relation['kind'] != 'occludes' or not relation.get('require_overlap')
                        or eid not in (relation['subject'], relation['object'])):
                    continue
                role, other = ('subject', 'object') if relation['subject'] == eid else ('object', 'subject')
                static = entities[relation[other]]
                if static['motion'] != 'static' or not relation.get(other+'_part'):
                    continue
                part = next((item for item in static['parts'] if item['id'] == relation[other+'_part']), None)
                if part is None or part['kind'] not in ('box', 'cylinder', 'sphere'):
                    continue
                transform_part = np.asarray(static['entity_to_world'][0]) @ np.asarray(part['canonical_to_entity'])
                landmark = relation.get(role+'_landmark')
                span = (entity['deformation']['landmarks'][landmark]['span'] if landmark
                        else relation.get(role+'_span'))
                selected_faces = faces
                if span:
                    levels = faces // 4
                    last = vertices.shape[1]//4 - 1
                    lo, hi = levels.min(1)/last, levels.max(1)/last
                    selected_faces = faces[((hi > span[0]) & (lo < span[1]))
                                           | ((lo == hi) & (lo >= span[0]) & (lo <= span[1]))]
                for source in relation['source_regions']:
                    t = source['frame']
                    camera = cameras[t]
                    block = primitive_depth(part['kind'], transform_part, intrinsics[t], camera, height, width)
                    region = polygon_mask(source['polygon'], height, width) & np.isfinite(block)
                    if role == 'subject':
                        visible = cv2.resize(mask[t].astype('uint8'), (width, height),
                                             interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
                        region &= visible
                    y, x = np.nonzero(region)
                    entry = dict(frame=t, obstacle=static['id'], part=part['id'], landmark=landmark,
                                 source_rays=len(x))
                    if len(x) < 3 or len(selected_faces) == 0:
                        tables.append((entry, None))
                        continue
                    sample = np.linspace(0, len(x)-1, min(len(x), 96)).round().astype(int)
                    x, y = x[sample], y[sample]
                    directions = np.column_stack((x, y, np.ones(len(x)))) @ np.linalg.inv(intrinsics[t]).T
                    directions = directions @ camera[:3, :3].T
                    block_depth = block[y, x]
                    fractions = np.zeros(len(vertices))
                    matches = np.zeros(len(vertices), dtype=bool)
                    for index, candidate in enumerate(vertices):
                        depth = intersect(camera[:3, 3], directions, candidate, selected_faces)[0]
                        overlap = np.isfinite(depth)
                        correct = overlap & ((depth < block_depth) if role == 'subject' else (depth > block_depth))
                        fractions[index] = correct.mean()
                        matches[index] = correct.sum() >= max(2, .25*len(x)) and correct.sum()*2 > overlap.sum()
                    costs[t] += 1. - fractions
                    counts[t] += 1
                    allowed[t] &= matches
                    entry.update(feasible_progress=int(matches.sum()), best_coverage=float(fractions.max()))
                    tables.append((entry, fractions))
    return costs/counts[:, None].clip(1), allowed, tables


def update_progress(entity, progress):
    state = entity['deformation']
    state['route']['progress'] = progress.tolist()
    centers, _, _ = meshes(entity, progress)
    poses = np.asarray(entity['entity_to_world']).copy()
    poses[:, :3, 3] = centers[:, centers.shape[1]//2]
    entity['entity_to_world'] = poses.tolist()
    state['controls'] = ((centers - poses[:, None, :3, 3]) @ poses[:, :3, :3]).tolist()


def refine(scene_path, interaction_report, out, *, source_crops=None, groups=()):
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
        raw_events = [entry for entry in report['passage_events']['after']
                      if entry['event']['subject'] == eid]
        strong = any(c.get('witness_strength',0) >= 2
                     for entry in raw_events for c in entry['event']['crossings'])
        crops = (source_crops or {}).get(eid)
        if crops is None:
            crops = crop_spans(mask)
        span = np.linalg.norm(np.diff(np.asarray(route['points']),axis=0),axis=1).sum()
        lo = max(length/2, initial[0]-length*.35) if strong else initial[0]
        hi = min(span-length/2, initial[-1]+length*.35) if strong else initial[-1]
        if any(crop['direction'] == 'entry' for crop in crops):
            lo = min(lo,length/2)
        if any(crop['direction'] == 'exit' for crop in crops):
            hi = max(hi,span-length/2)
        grid = np.unique(np.r_[np.linspace(lo, hi, 220), initial])
        _, vertices, faces = meshes(entity, grid)
        costs = image_costs(bundle, mask & active[:, None, None], vertices, faces)
        costs += .06 * ((grid - initial[:, None]) / length) ** 2
        crop_penalty, crop_allowed, crop_frames = projection_costs(bundle, vertices, crops)
        costs += crop_penalty
        surface_cost, surface_allowed, surfaces = surface_witnesses(
            scene, bundle, entity, vertices, faces, groups, mask)
        costs += 2 * surface_cost
        has_surface = any(fractions is not None for _, fractions in surfaces)
        crop_track_frames = visible_station_costs(bundle,vertices,entity['deformation'].get('track_keys',[]),
                                                  set(crop_frames),costs)
        locked = costs.copy()
        protected = lock_frames(report, eid, initial, locked, grid, active)
        timing = 'no_strong_windows'
        crop_status = 'not_observed'
        windows, sides = crossing_windows(scene,bundle,report,entity,vertices) if strong else ([],[])
        if windows or sides or crop_frames or has_surface:
            relaxed = costs.copy()
            relaxed[protected] += .8*((grid-initial[protected,None])/length)**2
            for t in np.flatnonzero(~active):
                relaxed[t, grid!=initial[t]] = np.inf
            trials = [
                (locked.copy(), True, True, 'satisfied_with_protected_frames'),
                (relaxed.copy(), True, True, 'satisfied_with_soft_occlusion_lock'),
            ]
            if has_surface:
                trials.append((relaxed.copy(), True, False, 'satisfied_with_soft_surface_order'))
            if crop_frames:
                trials.append((relaxed, False, False, 'satisfied_with_soft_crop'))
            progress = initial
            timing = 'infeasible_on_fixed_route'
            for choices, hard_crop, hard_surface, status in trials:
                enforce_crossing_windows(choices, windows, sides)
                if hard_surface:
                    choices[~surface_allowed] = np.inf
                if hard_crop:
                    choices[~crop_allowed] = np.inf
                trial = ordered_progress(choices, grid, initial, times, length, regularize_speed=True)
                if np.isfinite(choices[np.arange(len(trial)),np.searchsorted(grid,trial)]).all():
                    progress, timing = trial, status
                    break
            if crop_frames:
                selected = crop_allowed[crop_frames,np.searchsorted(grid,progress[crop_frames])]
                crop_status = ('satisfied' if selected.all() else 'partially_satisfied' if selected.any() else 'unmet')
        else:
            progress = ordered_progress(locked, grid, initial, times, length)
        selected = np.searchsorted(grid, progress)
        surface_report = [dict(row, selected_coverage=float(fractions[selected[row['frame']]]))
                          if fractions is not None else row for row, fractions in surfaces]
        update_progress(entity, progress)
        diagnostics[eid] = dict(protected_frames=protected, progress_before=initial.tolist(),
                                progress_after=progress.tolist(), mask_frames=np.flatnonzero(active).tolist(),
                                timing=timing, strong_windows=[row[-1] for row in windows],
                                side_witnesses=[row[-1] for row in sides], crop_spans=crops,
                                crop_status=crop_status, crop_track_frames=crop_track_frames,
                                surface_witnesses=surface_report,
                                crop_frames_without_candidates=[t for t in crop_frames if not crop_allowed[t].any()])
    validate_scene(result, len(bundle['times_s']))
    output = new_run(out)
    write_json(output/'scene.json', result)
    write_json(output/'report.json', dict(input_scene=reference(scene_path),
        interaction_report=reference(interaction_report), producer=reference(__file__),
        entities=diagnostics, seconds=time.monotonic()-start, metrics_role='advisory_only'))
    return output/'scene.json'
