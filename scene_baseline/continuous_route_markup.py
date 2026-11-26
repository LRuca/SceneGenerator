"""Compile and fit a timed route while keeping its source-linked obstacle order."""
from copy import deepcopy

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
import torch

from .finite_barrier import mesh_edges, mesh_penetration, sampled_penetration
from .geometry import part_mesh, rays, render_parts, scene_parts
from .route_corridor import evaluate_sweep
from .route_markup_fit import linear_sample, mode, plane_coordinates
from . import spline_joint
from .spline_box import mesh_faces, section_dimensions
from .structure_refinement import polygon_mask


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
        if abs(projection) < 1e-8:
            continue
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
        gate['time_range'] = [lo, hi]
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
                            and a.get('part') == b.get('part')
                            and a['frames'][0] > b['frames'][1]):
                        return None, [f'{previous["gate"]} and {gate_id} reverse the observed station order.']
        seen.add(gate_id)
        ordered.append(dict(gate=gate_id, frame=frame, side=side, relation=relation))
    return dict(entity=contract['entity'], waypoints=clean, visits=ordered), []


def solid_parts(scene, contract):
    ids = {g['obstacle'] for g in contract['gates']}
    solids = []
    for entity in scene['entities']:
        if entity['id'] not in ids:
            continue
        pose = np.asarray(entity['entity_to_world'][0])
        for part in entity['parts']:
            if part['kind'] not in SOLIDS:
                continue
            matrix = pose @ np.asarray(part['canonical_to_entity'])
            solids.append((entity['id'], part['id'], part['kind'], np.linalg.inv(matrix)))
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


def evaluate_route(events, contract, plan):
    """Verify the VLM visit order on the original source stations and windows."""
    gates = {g['id']: g for g in contract['gates']}
    last_by_station = {}
    checks = []
    for visit in plan['visits']:
        gate = gates[visit['gate']]
        checked = events[gate['index']]['crossings']
        selected = []
        for item in checked:
            loc = item['location']
            station = (loc['part'], loc.get('landmark'), loc.get('station'), tuple(loc.get('anchor', ())))
            if loc.get('side_only'):
                if item.get('side_at_witness'):
                    selected.append((station, float(loc['witness_frame'])))
                continue
            after = last_by_station.get(station, -np.inf)
            hits = [h['frame'] for h in item['hits'] if h['frame'] >= after
                    and h.get('side_matches') is not False and h.get('within_span') is not False
                    and h.get('clearance_radii', 0.) >= -.05]
            if hits:
                selected.append((station, min(hits)))
        if selected:
            for station, frame in selected:
                last_by_station[station] = max(frame, last_by_station.get(station, -np.inf))
        checks.append(dict(gate=gate['id'], matches=bool(selected),
                           witness_frames=[t for _, t in selected]))
    return checks


def mesh_clearance_loss(vertices, edges, solids):
    """Use the same finite 3D mesh-edge and vertex-sweep test as acceptance."""
    start = np.arange(len(vertices))
    intervals = np.stack((start, np.minimum(start + 1, len(vertices) - 1)), axis=-1)
    samples = vertices[intervals]
    depths = np.zeros((len(solids), len(intervals)))
    for i, (_, _, kind, inverse) in enumerate(solids):
        local = samples @ inverse[:3, :3].T + inverse[:3, 3]
        active = ((local.min(axis=(1, 2)) <= .5) & (local.max(axis=(1, 2)) >= -.5)).all(-1)
        if active.any():
            depths[i, active] = mesh_penetration(torch.as_tensor(local[active]), edges, kind).numpy()
    return depths


def occlusion_targets(scene, actor, frames, bundle, events):
    """Sample fixed source regions with the same camera and part names as final review."""
    eid = actor['id']
    if not events:
        return []
    entities = {e['id']: e for e in scene['entities']}
    _, h, w = bundle['depth'].shape
    width = 160
    height = round(width * h / w)
    resize = np.array([[width/w, 0, (width/w-1)/2], [0, height/h, (height/h-1)/2], [0, 0, 1]])
    first, last = frames[0], frames[-1]
    fixed = {}
    targets = []
    for event in events:
        if event['subject'] == eid:
            own, other = 'subject', 'object'
        elif event['object'] == eid:
            own, other = 'object', 'subject'
        else:
            continue
        peer = event[other]
        # The fixed side's named part must really have a renderable identity.
        peer_name = event.get(other + '_part')
        if event.get(other + '_landmark') or event.get(other + '_span'):
            continue
        own_name = event.get(own + '_part')
        span = event.get(own + '_span')
        landmark = event.get(own + '_landmark')
        if landmark:
            span = actor['deformation']['landmarks'][landmark]['span']
        for source in event.get('source_regions', ()):
            t = source['frame']
            if not first <= t <= last:
                continue
            if t not in fixed:
                scene_geometry = scene_parts(scene, t)
                rest = [p for p in scene_geometry if p['entity_id'] != eid]
                K = resize @ bundle['K'][t]
                camera = bundle['c2w'][t]
                origin, direction = rays(K, camera, height, width)
                nearest = render_parts(rest, K, camera, height, width)[0].ravel()
                fixed[t] = (rest, K, camera, origin, direction, nearest, {})
            rest, K, camera, origin, direction, nearest, layer_depth = fixed[t]
            layer = (peer, peer_name)
            if layer not in layer_depth:
                parts = [p for p in rest if p['entity_id'] == peer]
                if peer_name:
                    if any('component' in p for p in parts):
                        parts = [p for p in parts if p.get('component') == peer_name]
                    else:
                        names = [p['id'] for p in entities[peer]['parts']]
                        if peer_name not in names or len(names) != len(parts) or event.get(other + '_landmark'):
                            parts = []
                        else:
                            j = names.index(peer_name)
                            parts = parts[j:j + 1]
                layer_depth[layer] = render_parts(parts, K, camera, height, width)[0].ravel()
            depth = layer_depth[layer]
            region = polygon_mask(source['polygon'], height, width).ravel()
            pixels = np.flatnonzero(region & np.isfinite(depth))
            if not len(pixels):
                continue
            pixels = pixels[np.linspace(0, len(pixels) - 1, min(12, len(pixels))).round().astype(int)]
            if own == 'object':
                pixels = pixels[depth[pixels] <= nearest[pixels] + 1e-8]
                if not len(pixels):
                    continue
            fixed_depth = nearest if own == 'subject' else depth
            targets.append((t - first, own_name, span, own == 'subject', origin, direction[pixels], fixed_depth[pixels]))
    return targets


def mesh_occlusion_loss(meshes, targets, scale):
    terms = []
    for i, selected, span, front, origin, rays_for_region, depth in targets:
        best_alpha = torch.zeros(len(depth), dtype=torch.float64)
        best_depth = torch.full_like(best_alpha, torch.inf)
        other_depth = best_depth.clone()
        for name, values, faces in meshes:
            keep = torch.ones(len(faces), dtype=torch.bool)
            if span and (selected is None or name == selected):
                indices = faces // 4
                lo, hi = indices.amin(1) / (values.shape[1]//4 - 1), indices.amax(1) / (values.shape[1]//4 - 1)
                keep = ((hi > span[0]) & (lo < span[1])) | ((lo == hi) & (lo >= span[0]) & (lo <= span[1]))
            elif selected is not None and selected != name:
                keep[:] = False
            for mask, chosen in ((keep, True), (~keep, False)):
                if not mask.any():
                    continue
                alpha, camera_depth = spline_joint.ray_hits(
                    torch.as_tensor(values[i:i+1]), faces[mask], torch.as_tensor(origin[None, None]),
                    torch.as_tensor(rays_for_region[None]), scale * .025)
                if chosen:
                    best_alpha = torch.maximum(best_alpha, alpha[0])
                    best_depth = torch.minimum(best_depth, camera_depth[0])
                else:
                    other_depth = torch.minimum(other_depth, camera_depth[0])
        fixed = torch.as_tensor(depth)
        if front:
            delta = best_depth - torch.minimum(fixed, other_depth)
        else:
            delta = fixed - torch.minimum(best_depth, other_depth)
        order = torch.where(delta.isfinite(), (delta / scale).clamp_min(0.), 0.)
        terms.extend([((1 - best_alpha) / np.sqrt(len(depth))).numpy(),
                      (order / np.sqrt(len(depth))).numpy()])
    return np.concatenate(terms) if terms else np.empty(0)


def geometry_evaluator(actor, scene, frames, solids, bundle, events, scale):
    """Bind the visible mesh representation once for repeated solve evaluations."""
    if scene is None:
        return lambda value: np.empty(0)
    targets = occlusion_targets(scene, actor, frames, bundle, events)
    state = actor.get('deformation', {})
    kind = mode(actor)
    if kind == 'spline' and state.get('joint_sweep'):
        poses = np.asarray(actor['entity_to_world'])[frames]
        reference = np.asarray(state['section_reference'])[frames]
        # Spline controls are solved in world space, but terminal offsets and
        # section reference must follow the renderer's local convention.
        sampling, derivative = spline_joint.sampling_basis(len(state['controls'][0]))
        tensor = lambda x: torch.as_tensor(x, dtype=torch.float64)
        sampling, derivative = tensor(sampling), tensor(derivative)
        section = tensor(section_dimensions(state))
        reference = tensor(reference)
        terminal = None
        if profile := state.get('terminal_profile'):
            offsets = np.einsum('ti,tij->tj', np.asarray(profile['offsets'])[frames], poses[:, :3, :3])
            terminal = (tensor(offsets), tensor(np.asarray(profile['taper'])[frames]),
                        profile['station_sign'], profile.get('onset', .5))
        faces = torch.as_tensor(mesh_faces(len(sampling)).copy())
        edges = mesh_edges(faces)

        def clearance(value):
            controls = (value - poses[:, None, :3, 3]) @ poses[:, :3, :3]
            mesh = spline_joint.swept_vertices(tensor(controls), reference, section, sampling, derivative,
                                               terminal=terminal).numpy()
            mesh = mesh @ poses[:, :3, :3].transpose(0, 2, 1) + poses[:, None, :3, 3]
            name = actor['parts'][0]['id']
            return np.r_[mesh_clearance_loss(mesh, edges, solids).ravel(),
                         mesh_occlusion_loss([(name, mesh, faces)], targets, scale)]
        return clearance
    if kind in ('rigid', 'articulated'):
        parts = [[p for p in scene_parts(scene, t) if p['entity_id'] == actor['id']] for t in frames]
        keys = lambda row: [p.get('component', actor['parts'][i]['id'] if i < len(actor['parts']) else i)
                            for i, p in enumerate(row)]
        names = keys(parts[0])
        if names and all(keys(row) == names for row in parts):
            roots = np.asarray(actor['entity_to_world'])[frames, :3, 3]
            geometry = [[part_mesh(p)[:2] for p in row] for row in parts]
            meshes = [(name, np.asarray([v for v, _ in group]), torch.as_tensor(group[0][1].copy()))
                      for name, group in zip(names, zip(*geometry))]
            edges = [mesh_edges(faces) for _, _, faces in meshes]

            def clearance(value):
                delta = value[:, 0] - roots
                moved = [(name, v + delta[:, None], faces) for name, v, faces in meshes]
                collision = [mesh_clearance_loss(v, edge, solids).ravel() for (_, v, _), edge in zip(moved, edges)]
                return np.concatenate([*collision, mesh_occlusion_loss(moved, targets, scale)])
            return clearance
    # These representations are only audited on their final exported mesh.
    return lambda value: np.empty(0)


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


def fit_route(actor, bundle, contract, plan, view, solids, strength, *, sketch_seed=True, scene=None, events=()):
    """Fit continuous per-frame geometry with source reprojection and finite-side terms."""
    start, end = contract['frames']
    frames = np.arange(start, end + 1)
    state = actor.get('deformation', {})
    kind = mode(actor)
    basis = np.asarray(view['basis'])
    base = np.array([controls_at(actor, t) for t in frames])
    scale = max(np.ptp(base @ basis, axis=(0, 1)).max() / 5, 1e-5)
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
        for witness in gate['witnesses']:
            landmark = state.get('landmarks', {}).get(witness.get('landmark'))
            if kind in ('spline', 'route'):
                station = witness.get('station') if landmark is None else landmark['station']
                if station is None:
                    continue
            else:
                # Translation acts on every part. Do not replace an offset
                # part or canonical anchor with an invented entity-center observation.
                if scene is None:
                    continue
                station = .5
            lo, hi = witness['frames']
            if kind in ('rigid', 'articulated'):
                offsets = []
                for t in range(lo, hi + 1):
                    parts = [p for p in scene_parts(scene, t) if p['entity_id'] == actor['id']]
                    names = [p['id'] for p in actor['parts']]
                    part = next((p for p in parts if p.get('component') == witness['part']), None)
                    if part is None and len(parts) == len(names) and witness['part'] in names:
                        part = parts[names.index(witness['part'])]
                    if part is None or part['kind'] in ('cage', 'terrain'):
                        break
                    world = np.asarray(part['canonical_to_world']) @ [*witness.get('anchor', [0, 0, 0]), 1.]
                    offsets.append(world[:3] - base[t - start, 0])
                if len(offsets) != hi - lo + 1:
                    continue
                offsets = np.asarray(offsets)
            else:
                offsets = np.zeros((hi - lo + 1, 3))
            if witness.get('side_only'):
                t = witness['witness_frame']
                side_terms.append((t - start, station, gate, offsets[t - lo]))
            elif hi > lo:
                crossing_terms.append((lo, hi, station, gate, offsets, witness.get('witness_frame', (lo + hi) / 2)))

    image_wh = np.asarray(bundle['depth'].shape[:0:-1])
    pixel_tolerance = max(4., .035 * min(image_wh))
    tracks = [(r['frame'] - start, u, np.asarray(p) * image_wh)
              for r in state.get('track_keys', ()) if start <= r['frame'] <= end
              for u, p in zip(r['stations'], r['points'])]
    old_advance = np.linalg.norm(np.diff(base, axis=1), axis=-1)
    geometry = geometry_evaluator(actor, scene, frames, solids, bundle, events, scale)
    cadence = np.median(np.diff(time[frames]))
    relative_dt = np.diff(time[frames]) / cadence
    baseline_roots = np.array([station_point(c, .5) for c in base])
    protected_edges = [i for i, t in ((0, start - 1), (-1, end + 1))
                       if 0 <= t < len(time) and actor.get('exists', actor['renderable'])[t]]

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
        velocity = np.diff(root, axis=0) / relative_dt[:, None]
        shape = value - root[:, None]
        shape_velocity = np.diff(shape, axis=0) / relative_dt[:, None, None]
        costs = [.24 * flat, (strength * (root @ basis - sketch) / scale).ravel(),
                 (.85 * np.diff(velocity, axis=0) / scale).ravel(),
                 (.35 * np.diff(shape_velocity, axis=0) / scale).ravel(),
                 (.5 * delta[protected_edges] / scale).ravel(),
                 geometry(value)]
        if state.get('reference_length'):
            costs.append(.75 * (section_advance.sum(-1) - old_advance.sum(-1)) / scale)
        for t, station, gate, offset in side_terms:
            relative = station_point(value[t], station) + offset - gate['center']
            side = relative @ gate['lateral'] * sign_for(gate)
            costs.append(np.array([max(-side, 0.) / scale]))
        for lo, hi, station, gate, offsets, hint in crossing_terms:
            points = np.array([station_point(control, station) for control in value[lo - start:hi - start + 1]])
            relative = points + offsets - gate['center']
            forward = relative @ gate['forward']
            side = (relative @ gate['lateral']) * sign_for(gate)
            penalty = crossing_residual(forward, side, np.arange(lo, hi + 1), hint,
                                        max(gate['radius'], 1e-6), gate['radius'])
            costs.append(1.1 * np.asarray(penalty) / scale)
        costs.extend(.6 * (pixel(value, t, station) - p) / pixel_tolerance for t, station, p in tracks)
        return np.concatenate(costs)

    initial = np.zeros((len(key_frames), len(bend_stations), 2))
    centers = baseline_roots[key_frames - start] @ basis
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
                    samples.append(spline_joint.mesh_at_time(actor, float((times[t] + times[t + 1]) / 2))[0])
                samples.append(meshes[i + 1][j][0])
            samples = np.asarray(samples)
            for obstacle, part, kind, inverse in solids:
                local = samples @ inverse[:3, :3].T + inverse[:3, 3]
                if np.any(np.min(local, axis=(0, 1)) > .5) or np.any(np.max(local, axis=(0, 1)) < -.5):
                    continue
                depth = sampled_penetration(local, faces, kind)
                if depth > .025:
                    key = (obstacle, part, t)
                    measured[key] = max(depth, measured.get(key, 0.))
    return measured
