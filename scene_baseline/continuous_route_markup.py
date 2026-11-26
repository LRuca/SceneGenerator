"""Compile and fit a timed route while keeping its source-linked obstacle order."""
from copy import deepcopy

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull

from .finite_barrier import sampled_penetration
from .geometry import part_mesh, scene_parts
from .route_corridor import evaluate_sweep
from .route_markup_fit import linear_sample, mode, plane_coordinates
from .spline_box import section_dimensions


SOLIDS = {'box', 'cylinder', 'sphere'}


def route_contract(scene, bundle, events, entity_id, failed):
    """Offer source-bound lateral passages throughout the same visible run."""
    entity = next(e for e in scene['entities'] if e['id'] == entity_id)
    up = np.asarray(scene['ground_normal'], float)
    up /= np.linalg.norm(up)
    shown = np.asarray(entity['renderable'], bool)
    runs = np.flatnonzero(np.diff(shown.astype(int), prepend=0, append=0)).reshape(-1, 2)
    obstacles = {e['id']: e for e in scene['entities'] if e['motion'] == 'static'}
    gates = []
    for i, row in enumerate(events):
        if row['kind'] != 'passage':
            continue
        event = row['event']
        obstacle = obstacles.get(event.get('object'))
        if (event['subject'] != entity['id']
                or event.get('side') not in ('near', 'far') or not obstacle or not event.get('evidence')):
            continue
        part = next((p for p in obstacle['parts'] if p['id'] == event['object_part']), None)
        if not part or part['kind'] not in SOLIDS:
            continue
        assembly = np.asarray(obstacle['entity_to_world'][0])
        matrix = assembly @ np.asarray(part['canonical_to_entity'])
        forward = assembly[:3, 'xyz'.index(event['axis'][-1])].copy()
        forward -= (forward @ up) * up
        if np.linalg.norm(forward) < 1e-8:
            continue
        forward /= np.linalg.norm(forward)
        if event['axis'].startswith('-'):
            forward *= -1
        lateral = np.cross(up, forward)
        first = min(c['frames'][0] for c in event['crossings'])
        last = max(c['frames'][1] for c in event['crossings'])
        camera = bundle['c2w'][first:last + 1, :3, 3].mean(0)
        projection = (camera - matrix[:3, 3]) @ lateral
        near = 1 if projection >= 0 else -1
        vertices = part_mesh(dict(kind=part['kind'], canonical_to_world=matrix))[0]
        radius = float(np.max(abs((vertices - matrix[:3, 3]) @ lateral)))
        gates.append(dict(id=f'g{i}', index=i, obstacle=event['object'], part=part['id'],
                          side=event['side'], near_sign=near, frames=[first, last],
                          witnesses=event['crossings'], evidence=event['evidence'],
                          center=matrix[:3, 3].tolist(), forward=forward.tolist(),
                          lateral=lateral.tolist(), radius=radius))
    candidates = []
    for start, stop in runs:
        if stop - start < 3:
            continue
        run = [g for g in gates if start <= g['frames'][0] <= g['frames'][1] < stop]
        relevant = any(g['index'] in failed or any(
            x.get('obstacle') == g['obstacle'] and x.get('part') == g['part']
            and start <= x['focus'] < stop for x in failed.values()) for g in run)
        if len({(g['obstacle'], g['part']) for g in run}) >= 2 and relevant:
            candidates.append((start.item(), stop.item() - 1, run))
    if not candidates:
        return None
    first, last, gates = max(candidates, key=lambda item: (len(item[2]), item[1] - item[0]))
    for gate in gates:
        lo, hi = gate['frames']
        width = max(2, hi - lo)
        gate['time_range'] = [max(first, lo - width), min(last, hi + width)]
        boundary = {t for t in (first, last) if lo <= t <= hi}
        boundary.update(c['witness_frame'] for c in gate['witnesses'] if c.get('side_only'))
        gate['boundary_frames'] = sorted(boundary)
        gate['boundary_side_allowed'] = bool(boundary)
    occlusions = []
    route_obstacles = {g['obstacle'] for g in gates}
    for row in events:
        event = row['event']
        if row['kind'] != 'occludes' or not event.get('enforce_local_order') or not event.get('source_regions'):
            continue
        actor_end = 'subject' if event['subject'] == entity_id else 'object'
        obstacle_end = 'object' if actor_end == 'subject' else 'subject'
        obstacle = event[obstacle_end]
        part = event.get(obstacle_end + '_part')
        if event[actor_end] != entity_id or obstacle not in route_obstacles or not part:
            continue
        frames = sorted({r['frame'] for r in event['source_regions'] if first <= r['frame'] <= last})
        if frames:
            occlusions.append(dict(obstacle=obstacle, part=part, frames=frames,
                                   actor_station=event.get(actor_end + '_landmark'),
                                   actor_in_front=actor_end == 'subject'))
    return dict(entity=entity['id'], frames=[first, last], gates=gates, occlusions=occlusions)


def parse_route(reply, contract):
    """Validate temporal and semantic intent before any spatial fitting."""
    if reply.get('route') is None:
        return None, []
    route = reply['route']
    if not isinstance(route, dict) or route.get('entity') != contract['entity']:
        return None, ['The route must identify the offered entity.']
    start, end = contract['frames']
    points = route.get('waypoints')
    if not isinstance(points, list) or not 3 <= len(points) <= 32:
        return None, ['Use 3 to 32 timed waypoints on the common top canvas.']
    clean = []
    for point in points:
        if not isinstance(point, dict):
            return None, ['Each waypoint needs a frame and a point on the top canvas.']
        frame = point.get('frame')
        try:
            uv = np.asarray(point.get('uv'), float)
        except (TypeError, ValueError):
            return None, ['Waypoint coordinates must be numeric.']
        if (type(frame) is not int or not start <= frame <= end or (clean and frame <= clean[-1]['frame'])
                or uv.shape != (2,) or not np.isfinite(uv).all() or np.any(uv < 0) or np.any(uv >= 1)):
            return None, ['Use strictly increasing in-range frames and normalized top-canvas coordinates.']
        clean.append(dict(frame=frame, uv=uv.tolist()))
    if clean[0]['frame'] != start or clean[-1]['frame'] != end:
        return None, ['The first and last waypoints must cover the offered source interval.']

    gates = {g['id']: g for g in contract['gates']}
    visits = route.get('visits')
    if not isinstance(visits, list) or len(visits) != len(gates):
        return None, ['List each source-bound gate once in travel order.']
    seen, ordered = set(), []
    for visit in visits:
        gate_id = visit.get('gate') if isinstance(visit, dict) else None
        if not isinstance(gate_id, str) or gate_id not in gates or gate_id in seen:
            return None, ['Use each supplied gate ID exactly once.']
        gate = gates[gate_id]
        frame, side, relation = (visit.get(k) for k in ('frame', 'side', 'relation'))
        if side != gate['side']:
            return None, [f'{gate_id} conflicts with the source-witnessed {gate["side"]} side.']
        if (type(frame) is not int or not gate['time_range'][0] <= frame <= gate['time_range'][1]
                or (ordered and frame < ordered[-1]['frame'])):
            return None, [f'{gate_id} has a time outside its source range or reverses visit order.']
        if relation != 'pass' and not (relation == 'boundary_side' and gate['boundary_side_allowed']):
            return None, [f'{gate_id} requires a passage unless its clip-boundary side is offered.']
        for previous in ordered:
            before = gates[previous['gate']]['witnesses']
            for a in before:
                for b in gate['witnesses']:
                    if (a.get('landmark') and a['landmark'] == b.get('landmark')
                            and a['frames'][0] > b['frames'][1]):
                        return None, [f'{previous["gate"]} and {gate_id} reverse the observed station order.']
        seen.add(gate_id)
        ordered.append(dict(gate=gate_id, frame=frame, side=side, relation=relation))
    return dict(entity=contract['entity'], waypoints=clean, visits=ordered), []


def solid_parts(scene, contract, basis):
    ids = {g['obstacle'] for g in contract['gates']}
    normal = np.cross(basis[:, 0], basis[:, 1])
    solids = []
    for entity in scene['entities']:
        if entity['id'] not in ids:
            continue
        pose = np.asarray(entity['entity_to_world'][0])
        for part in entity['parts']:
            if part['kind'] not in SOLIDS:
                continue
            matrix = pose @ np.asarray(part['canonical_to_entity'])
            vertices = part_mesh(dict(kind=part['kind'], canonical_to_world=matrix))[0]
            footprint = ConvexHull(vertices @ basis).equations
            low, high = (vertices @ normal).min(), (vertices @ normal).max()
            solids.append((entity['id'], part['id'], part['kind'], np.linalg.inv(matrix), footprint, low, high))
    return solids


def controls_at(actor, frame):
    state = actor.get('deformation', {})
    pose = np.asarray(actor['entity_to_world'][frame])
    if state.get('route'):
        route = state['route']
        return evaluate_sweep(route, route['times_s'][frame], len(state['controls'][frame])).numpy()
    if mode(actor) == 'spline':
        return np.asarray(state['controls'][frame]) @ pose[:3, :3].T + pose[:3, 3]
    return pose[None, :3, 3]


def station_point(controls, station):
    return controls[0] if len(controls) == 1 else linear_sample(controls, station)


def sign_for(gate):
    return gate['near_sign'] if gate['side'] == 'near' else -gate['near_sign']


def evaluate_route(actor, contract, plan):
    """Check each selected side at a forward crossing of the same reference track."""
    start, end = contract['frames']
    track = np.array([station_point(controls_at(actor, t), .5) for t in range(start, end + 1)])
    gates = {g['id']: g for g in contract['gates']}
    after = start - 1.
    checks = []
    for visit in plan['visits']:
        gate = gates[visit['gate']]
        lo, hi = gate['time_range']
        rel = track - gate['center']
        forward = rel @ gate['forward']
        side = (rel @ gate['lateral']) * sign_for(gate)
        margin = gate['radius']
        if visit['relation'] == 'boundary_side':
            candidates = [(float(t), side[t - start]) for t in gate['boundary_frames']
                          if abs(forward[t - start]) <= max(margin * 2, 1e-6)]
        else:
            steps = np.flatnonzero((forward[:-1] <= 0) & (forward[1:] >= 0)
                                    & (np.diff(forward) > 1e-8))
            candidates = []
            for i in steps:
                mix = -forward[i] / (forward[i + 1] - forward[i])
                t = start + i + mix
                if lo <= t <= hi:
                    candidates.append((t, (1 - mix) * side[i] + mix * side[i + 1]))
        ordered = [(t, y) for t, y in candidates if t >= after]
        valid = [(t, y) for t, y in ordered if y >= margin]
        choice = min(valid, default=None)
        if choice:
            after = choice[0]
        check = dict(gate=gate['id'], matches=choice is not None,
                     crossing_frame=float(choice[0]) if choice else None)
        if not choice:
            if ordered:
                check.update(reason='wrong_side_or_insufficient_center_clearance',
                             best_side_margin=float(max(y for _, y in ordered) - margin))
            elif candidates:
                check['reason'] = 'crossing_order'
            else:
                check['reason'] = ('no_boundary_side_sample' if visit['relation'] == 'boundary_side'
                                   else 'no_forward_crossing_in_window')
        checks.append(check)
    return checks


def crossing_residual(forward, side, frames, hint, radius, margin):
    """Localize a forward crossing inside a time range instead of pinning a frame."""
    advance = np.diff(forward)
    fraction = np.clip(-forward[:-1] / np.maximum(advance, 1e-8), 0., 1.)
    approach = abs(forward[:-1] + fraction * advance)
    crossing_frames = frames[:-1] + fraction
    score = -4. * approach / radius - .15 * abs(crossing_frames - hint)
    weights = np.exp(score - score.max())
    at_crossing = np.average(side[:-1] + fraction * np.diff(side), weights=weights)
    return [max(margin - at_crossing, 0.), max(forward[0], 0.), max(-forward[-1], 0.)]


def fit_route(actor, bundle, contract, plan, view, solids, strength, *, sketch_seed=True):
    """Fit continuous per-frame geometry with source reprojection and finite-side terms."""
    start, end = contract['frames']
    frames = np.arange(start, end + 1)
    state = actor.get('deformation', {})
    kind = mode(actor)
    basis = np.asarray(view['basis'])
    normal = np.cross(basis[:, 0], basis[:, 1])
    base = np.array([controls_at(actor, t) for t in frames])
    section_half = float(section_dimensions(state)[1]) / 2 if kind in ('spline', 'route') else 0.
    scale = max(np.ptp(base @ basis, axis=(0, 1)).max() / 5, section_half, 1e-5)
    control_stations = np.linspace(0., 1., base.shape[1])
    bend_stations = [0., .5, 1.] if kind == 'spline' else [.5]
    shape_weights = np.stack([np.interp(control_stations, bend_stations, unit)
                              for unit in np.eye(len(bend_stations))], axis=1)
    key_frames = np.array(sorted({w['frame'] for w in plan['waypoints']} | {v['frame'] for v in plan['visits']}
                                 | set(np.linspace(start, end, min(18, len(frames))).round().astype(int))))
    time = np.asarray(bundle['times_s'])
    time_weights = np.stack([np.interp(time[frames], time[key_frames], unit)
                             for unit in np.eye(len(key_frames))], axis=1)
    key_xy = [plane_coordinates(w['uv'], view) for w in plan['waypoints']]
    sketch = PchipInterpolator(time[[w['frame'] for w in plan['waypoints']]], key_xy)(time[frames])
    gates = {g['id']: g for g in contract['gates']}
    crossing_terms, side_terms = [], []
    for visit in plan['visits']:
        gate = gates[visit['gate']]
        if visit['relation'] == 'pass':
            lo, hi = gate['time_range']
            crossing_terms.append((lo, hi, .5, gate, visit['frame'], 1.8))
        else:
            near = min(gate['boundary_frames'], key=lambda frame: abs(frame - visit['frame']))
            side_terms.append((near - start, .5, gate, True))
        for witness in gate['witnesses']:
            station = witness.get('station', state.get('landmarks', {}).get(witness.get('landmark'), {})
                                  .get('station', .5))
            lo, hi = witness['frames']
            if witness.get('side_only'):
                side_terms.append((witness['witness_frame'] - start, station, gate, False))
            elif hi > lo:
                crossing_terms.append((lo, hi, station, gate, witness.get('witness_frame', (lo + hi) / 2), 1.1))

    image_wh = np.asarray(bundle['depth'].shape[:0:-1])
    pixel_tolerance = max(4., .035 * min(image_wh))
    tracks = [(r['frame'] - start, u, np.asarray(p) * image_wh)
              for r in state.get('track_keys', ()) if start <= r['frame'] <= end
              for u, p in zip(r['stations'], r['points'])]
    projected_base = []
    for frame, control in zip(frames, base):
        root = station_point(control, .5)
        camera = bundle['c2w'][frame]
        q = ((root - camera[:3, 3]) @ camera[:3, :3]) @ bundle['K'][frame].T
        projected_base.append(q[:2] / max(q[2], 1e-6) + .5)
    anchor_indices = np.r_[0, len(frames) - 1]
    control_height = base @ normal
    nearby = [(eq, (control_height >= low - section_half) & (control_height <= high + section_half))
              for _, _, _, _, eq, low, high in solids]
    old_advance = np.linalg.norm(np.diff(base, axis=1), axis=-1)

    def shift(flat):
        delta = flat.reshape(len(key_frames), len(bend_stations), 2)
        return np.einsum('tk,kbd,cb->tcd', time_weights, delta, shape_weights) @ basis.T * scale

    def pixel(value, local_frame, station):
        frame = frames[local_frame]
        camera = bundle['c2w'][frame]
        point = station_point(value[local_frame], station)
        q = ((point - camera[:3, 3]) @ camera[:3, :3]) @ bundle['K'][frame].T
        return q[:2] / max(q[2], 1e-6) + .5

    def residual(flat):
        delta = shift(flat)
        value = base + delta
        root = np.array([station_point(c, .5) for c in value])
        section_advance = np.linalg.norm(np.diff(value, axis=1), axis=-1)
        costs = [.24 * flat, (strength * (root @ basis - sketch) / scale).ravel(),
                 (.85 * np.diff(delta, n=2, axis=0) / scale).ravel(),
                 (.75 * (section_advance - old_advance) / scale).ravel(),
                 (.5 * delta[anchor_indices] / scale).ravel()]
        xy = value @ basis
        mid = (xy[1:] + xy[:-1]) / 2
        for eq, active in nearby:
            for sample, mask in ((xy, active), (mid, active[1:] | active[:-1])):
                signed = (sample @ eq[:, :2].T + eq[:, 2]).max(-1)
                costs.append(1.5 * np.maximum(section_half - signed[mask], 0.) / scale)
        for t, station, gate, boundary in side_terms:
            relative = station_point(value[t], station) - gate['center']
            side = relative @ gate['lateral'] * sign_for(gate)
            costs.append(np.array([2.5 * max(gate['radius'] + section_half - side, 0.) / scale]))
            if boundary:
                costs.append(np.array([max(abs(relative @ gate['forward']) - 2 * gate['radius'], 0.) / scale]))
        for lo, hi, station, gate, hint, weight in crossing_terms:
            points = np.array([station_point(control, station) for control in value[lo - start:hi - start + 1]])
            relative = points - gate['center']
            forward = relative @ gate['forward']
            side = (relative @ gate['lateral']) * sign_for(gate)
            margin = gate['radius'] + section_half
            penalty = crossing_residual(forward, side, np.arange(lo, hi + 1), hint, max(margin, 1e-6), margin)
            costs.append(weight * np.asarray(penalty) / scale)
        costs.extend(.6 * (pixel(value, t, station) - p) / pixel_tolerance for t, station, p in tracks)
        costs.extend(.3 * (pixel(value, t, .5) - projected_base[t]) / pixel_tolerance for t in range(len(frames)))
        return np.concatenate(costs)

    initial = np.zeros((len(key_frames), len(bend_stations), 2))
    centers = np.array([station_point(base[t - start], .5) for t in key_frames]) @ basis
    if sketch_seed:
        initial[:] = ((sketch[key_frames - start] - centers) / scale)[:, None, :].clip(-2., 2.)
    fitted = least_squares(residual, initial.ravel(), bounds=(-2.5, 2.5), loss='soft_l1', max_nfev=28)
    delta = shift(fitted.x)
    updated = deepcopy(actor)
    poses = np.asarray(actor['entity_to_world'], float)
    if kind == 'route':
        route = updated['deformation']['route']
        path = np.asarray(route['points'])
        arc = np.r_[0., np.linalg.norm(np.diff(path, axis=0), axis=1).cumsum()]
        progress = np.asarray(route['progress'])
        offsets = np.zeros((len(progress), 3))
        offsets[frames] = delta[:, 0]
        samples = np.unique(np.r_[arc, progress.clip(arc[0], arc[-1])])
        times = np.unique(progress, return_index=True)[1]
        path = np.stack([np.interp(samples, arc, column) for column in path.T], axis=1)
        path += np.stack([np.interp(samples, progress[times], column[times], left=0., right=0.)
                          for column in offsets.T], axis=1)
        shifted_arc = np.r_[0., np.linalg.norm(np.diff(path, axis=0), axis=1).cumsum()]
        if np.any(np.diff(shifted_arc) <= 1e-8):
            raise ValueError('Continuous route collapsed a shared path segment')
        route['points'] = path.tolist()
        shifted_progress = np.interp(progress, samples, shifted_arc)
        shifted_progress += progress - progress.clip(samples[0], samples[-1])
        route['progress'] = shifted_progress.tolist()
        for t in np.flatnonzero(actor['renderable']):
            poses[t, :3, 3] = station_point(controls_at(updated, t), .5)
    elif kind == 'spline':
        local = np.asarray(state['controls'], float)
        value = base + delta
        local[frames] = (value - poses[frames, None, :3, 3]) @ poses[frames, :3, :3]
        updated['deformation']['controls'] = local.tolist()
    else:
        poses[frames, :3, 3] += delta[:, 0]
    updated['entity_to_world'] = poses.tolist()
    return updated


def neighboring_penetrations(scene, contract, solids, times):
    """Check real mesh and inter-frame sweeps against every bound assembly member."""
    first, last = contract['frames']
    subject = contract['entity']
    actor = next(e for e in scene['entities'] if e['id'] == subject)
    span = range(max(0, first - 1), min(len(times), last + 2))
    meshes = [[part_mesh(p)[:2] for p in scene_parts(scene, t) if p['entity_id'] == subject] for t in span]
    measured = {}
    for i, (t, parts) in enumerate(zip(span, meshes)):
        for j, (vertices, faces) in enumerate(parts):
            samples = [vertices]
            if i + 1 < len(meshes) and j < len(meshes[i + 1]) and meshes[i + 1][j][0].shape == vertices.shape:
                if mode(actor) == 'route':
                    from .spline_joint import mesh_at_time
                    samples.append(mesh_at_time(actor, float((times[t] + times[t + 1]) / 2))[0])
                samples.append(meshes[i + 1][j][0])
            samples = np.asarray(samples)
            for obstacle, part, kind, inverse, _, _, _ in solids:
                local = samples @ inverse[:3, :3].T + inverse[:3, 3]
                if np.any(np.min(local, axis=(0, 1)) > .5) or np.any(np.max(local, axis=(0, 1)) < -.5):
                    continue
                depth = sampled_penetration(local, faces, kind)
                if depth > .025:
                    key = (obstacle, part, t)
                    measured[key] = max(depth, measured.get(key, 0.))
    return measured
