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
from .source_visibility_constraints import source_occlusion_counts
from .spline_box import mesh_faces, section_dimensions, terminal_length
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


def make_meshes(points, state, offsets, taper, reference, sign, onset):
    basis, derivative = sampling_basis(len(points))
    offsets, taper, basis, derivative = [torch.as_tensor(v, dtype=torch.float64)
                                          for v in (offsets, taper, basis, derivative)]
    poses = torch.as_tensor(points[None], dtype=torch.float64).expand(len(offsets), -1, -1)
    up = poses.new_tensor(reference).expand(len(poses), 3)
    section = poses.new_tensor(section_dimensions(state))
    vertices = swept_vertices(poses, up, section, basis, derivative,
                              terminal=(offsets, taper, sign, onset))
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


def world_controls(entity, frame):
    state = entity['deformation']
    route = state.get('route')
    if route:
        points = evaluate_sweep(route, route['times_s'][frame], len(state['controls'][0])).numpy()
        return points, state['ground_normal']
    pose = np.asarray(entity['entity_to_world'][frame])
    points = np.asarray(state['controls'][frame]) @ pose[:3, :3].T + pose[:3, 3]
    return points, np.asarray(state['section_reference'][frame]) @ pose[:3, :3].T


def local_exit_direction(entity, bundle, spans):
    votes = []
    for span in spans:
        if span['direction'] != 'exit':
            continue
        for sample in span['samples']:
            t = sample['frame']
            points, _ = world_controls(entity, t)
            uv, depths = project_points(bundle, points[[0, -1]], t)
            edge = edge_coordinates(uv, span['side'])
            if np.all(depths > 0) and edge.min() < 0 < edge.max():
                votes.append(1 if edge[1] < edge[0] else -1)
    if len(votes) < 2 or abs(sum(votes)) < .6 * len(votes):
        return None
    return 1 if sum(votes) > 0 else -1


def fit_profile(scene, entity, bundle, spans, masks, groups, *, onset=.5):
    state = entity['deformation']
    route = state.get('route')
    length = route['length'] if route else terminal_length(state)
    sign = route.get('station_sign', 1) if route else local_exit_direction(entity, bundle, spans)
    if sign is None:
        return None, []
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
            points, reference = world_controls(entity, t)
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
            meshes, faces = make_meshes(points, state, delta, widths, reference, sign, onset)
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
    return dict(offsets=offsets.tolist(), taper=taper.tolist(), station_sign=sign, onset=onset), evidence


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
            for frame in row['frames']:
                overlap, front = source_occlusion_counts(frame)
                if overlap and front * 2 >= overlap:
                    successes.add((index, frame['frame']))
    return successes


def witnessed_crossings(events):
    """Keep observed crossing order independent of separate clearance failures."""
    return {(i, j) for i, row in enumerate(events) if row['kind'] == 'passage'
            for j, crossing in enumerate(row['crossings'])
            if (crossing['location'].get('witness_strength', 0) >= 2
                or 'order' in row['event'].get('action_predicates', ()))
            and not crossing['location'].get('side_only')
            and any(hit.get('side_matches') is not False and hit.get('within_span') is not False
                    for hit in crossing['hits'])}


def protected_frames(events, losses):
    protected = {}
    for index, sample in losses:
        row = events[index]
        event = row['event']
        if row['kind'] == 'passage':
            entities = [event['subject']]
            first, last = row['crossings'][sample]['location']['frames']
        elif row['kind'] == 'occludes':
            entities = [event['subject'], event['object']]
            first = last = sample
        else:
            entities = [row['entity']]
            first = last = sample
        for eid in entities:
            protected.setdefault(eid, set()).update(range(first, last + 1))
    return protected



def refine(scene_path, groups, spatial, out):
    """Select a trailing-shape candidate only after replaying source constraints."""
    crops = {e['id']: e['continuous_crop_spans'] for e in spatial.get('entities', [])
             if e.get('continuous_crop_spans')}
    if not crops:
        return scene_path
    scene, _, bundle = load_scene(scene_path)
    supported = {entity['id'] for entity in scene['entities'] if entity['id'] in crops
                 and entity.get('deformation', {}).get('joint_sweep') and
                 any(span['direction'] == 'exit' for span in crops[entity['id']])}
    if not supported:
        return scene_path
    _, _, _, _, masks, ids = load_observations(*(verify(scene[k]) for k in
                                                ('geometry_manifest', 'hypothesis', 'masks_manifest')))
    def model(onset):
        trial = deepcopy(scene)
        diagnostics = {}
        for entity in trial['entities']:
            eid = entity['id']
            if eid not in supported or eid not in ids:
                continue
            profile, rows = fit_profile(scene, entity, bundle, crops[eid], masks[ids.index(eid)], groups, onset=onset)
            diagnostics[eid] = rows
            if profile is not None:
                state = entity['deformation']
                state.get('route', state)['terminal_profile'] = profile
        return trial, diagnostics

    trial, diagnostics = model(.5)
    folder = new_run(out)
    report = dict(input_scene=reference(scene_path), entities=diagnostics, applied=False)
    if trial == scene:
        write_json(folder/'report.json', report)
        return scene_path
    validate_scene(trial, len(bundle['times_s']))
    candidate = folder/'scene.json'
    write_json(candidate, trial)
    before = folder/'before.json'
    review(scene_path, groups, spatial, before, measure_occupancy=True)
    baseline = read_json(before)
    old = observed_success(baseline['events'])
    ordered_before = witnessed_crossings(baseline['events'])

    def evaluate(path, label):
        audit = folder/f'{label}.json'
        review(path, groups, spatial, audit, measure_occupancy=True)
        updated = read_json(audit)
        new = observed_success(updated['events'])
        missing_order = ordered_before - witnessed_crossings(updated['events'])
        return (old - new) | missing_order, new - old, updated['source_occupancy_iou'], missing_order

    losses, gains, occupancy, missing_order = evaluate(candidate, 'after')
    recover_order = bool(missing_order)
    report['full_profile_lost_checks'] = sorted(losses)
    report['full_profile_lost_crossings'] = sorted(missing_order)
    if losses:
        protected = protected_frames(baseline['events'], losses)
        report['restored_frames'] = {eid: sorted(frames) for eid, frames in protected.items()}
        changed = False
        for entity in trial['entities']:
            eid = entity['id']
            if eid not in diagnostics or eid not in protected:
                continue
            state = entity['deformation']
            profile = state.get('route', state).get('terminal_profile')
            if profile is None:
                continue
            for t in protected[eid]:
                profile['offsets'][t], profile['taper'][t] = [0., 0., 0.], 1.
                changed = True
        if changed:
            candidate = folder/'scoped_scene.json'
            validate_scene(trial, len(bundle['times_s']))
            write_json(candidate, trial)
            losses, gains, occupancy, _ = evaluate(candidate, 'scoped_after')

    if recover_order:
        narrow, narrow_diagnostics = model(.75)
        if narrow != scene:
            trial_path = folder/'narrow_scene.json'
            validate_scene(narrow, len(bundle['times_s']))
            write_json(trial_path, narrow)
            rejected, gained, visible, wrong = evaluate(trial_path, 'narrow_after')
            report['narrow_profile'] = dict(lost_checks=sorted(rejected), added_checks=sorted(gained),
                                            lost_crossings=sorted(wrong), source_occupancy_iou=visible)
            if not rejected and (losses or (len(gained), sum(visible.values())) >
                                 (len(gains), sum(occupancy.values()))):
                candidate, losses, gains, occupancy = trial_path, rejected, gained, visible
                report['entities'] = narrow_diagnostics
                report['selected_onset'] = .75

    original = baseline['source_occupancy_iou']
    improved = any(occupancy.get(eid, 0.) > original.get(eid, 0.) + .002 for eid in supported)
    report.update(lost_checks=sorted(losses), added_checks=sorted(gains),
                  iou_before=original, iou_after=occupancy,
                  applied=not losses and (bool(gains) or improved))
    write_json(folder/'report.json', report)
    return candidate if report['applied'] else scene_path
