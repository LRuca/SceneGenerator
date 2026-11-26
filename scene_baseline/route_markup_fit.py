"""Fit bounded geometry candidates from source-linked markup on synchronized views."""
from copy import deepcopy

import numpy as np
from scipy.optimize import least_squares

from . import spline_box
from .route_corridor import evaluate_sweep


def mode(entity):
    if 'continuous_motion' in entity or entity['motion'] == 'static':
        return None
    state = entity.get('deformation', {})
    if state.get('schema') == spline_box.SCHEMA:
        return 'route' if state.get('route') else 'spline'
    if entity['motion'] == 'rigid':
        return 'rigid'
    if state.get('schema') in ('scene_baseline.human_hinge.v6', 'scene_baseline.articulated_proxy.v15'):
        return 'articulated'
    return None


def display_point(world, view):
    return np.asarray(world) @ np.asarray(view['basis']) * view['scale'] + view['shift']


def plane_coordinates(uv, view):
    return (np.asarray(uv) * view['size'] - .5 - view['shift']) / view['scale']


def source_pixels(world, bundle, frame):
    camera = bundle['c2w'][frame]
    xyz = (world - camera[:3, 3]) @ camera[:3, :3]
    if xyz[2] <= 1e-7:
        return np.full(2, -1e3)
    uv = xyz @ bundle['K'][frame].T
    return uv[:2] / uv[2] + .5


def linear_sample(points, station):
    n = len(points) - 1
    index = min(int(station * n), n - 1)
    fraction = station * n - index
    return (1 - fraction) * points[index] + fraction * points[index + 1]


def marks(reply, request, scene, masks):
    """Validate identity, canvas version, exact offered frame and positive source pixels."""
    found, rejected = [], []
    entities = {e['id']: e for e in scene['entities']}
    targets = {t['entity']: t for t in request['targets']}
    evidence = {item['id']: item for item in request['evidence']}
    views = request['views']
    seen = set()
    rows = reply.get('points')
    if not isinstance(rows, list):
        return found, ['points must be an array']
    for index, row in enumerate(rows[:28]):
        if not isinstance(row, dict):
            rejected.append(index)
            continue
        fields = [row.get(k) for k in ('entity', 'landmark', 'canvas', 'evidence_id')]
        if any(not isinstance(x, str) for x in fields):
            rejected.append(index)
            continue
        actor, landmark, key, witness = fields
        canvas, target, source = views.get(key), targets.get(actor), evidence.get(witness)
        if not (canvas and target and source and source['entity'] == actor
                and canvas['frame'] in source['frames'] and canvas['frame'] in target['frames']
                and landmark in target['landmarks'] and entities[actor]['renderable'][canvas['frame']]):
            rejected.append(index)
            continue
        if source.get('landmark') and landmark != source['landmark'] and landmark != 'root':
            rejected.append(index)
            continue
        try:
            uv = np.asarray(row.get('uv'), dtype=float)
        except (TypeError, ValueError):
            rejected.append(index)
            continue
        identity = (actor, landmark, key)
        if (uv.shape != (2,) or not np.isfinite(uv).all() or np.any(uv < 0.) or np.any(uv >= 1.)
                or identity in seen):
            rejected.append(index)
            continue
        frame = canvas['frame']
        if canvas['kind'] == 'source':
            if landmark == 'root' or actor not in masks:
                rejected.append(index)
                continue
            mask = masks[actor][frame]
            wh = np.asarray(mask.shape[::-1])
            x, y = (uv * wh).astype(int)
            if not mask[y, x]:
                rejected.append(index)
                continue
        seen.add(identity)
        found.append(dict(entity=actor, landmark=landmark, frame=frame,
                          canvas=key, evidence_id=witness, uv=uv.tolist()))
    return found, rejected


def time_weights(n, frames, shown, pad):
    """Share displacements between timed keys and taper into observed neighbors."""
    time = np.arange(n)
    weights = np.zeros((n, len(frames)))
    cuts = [i + 1 for i, (a, b) in enumerate(zip(frames, frames[1:]))
            if b - a > 2 * pad + 1 or not shown[a:b+1].all()]
    breaks = np.flatnonzero(np.diff(shown.astype(int), prepend=0, append=0))
    for cluster in np.split(np.arange(len(frames)), cuts):
        first, last = frames[cluster[0]], frames[cluster[-1]]
        containing = next(((start, stop) for start, stop in breaks.reshape(-1, 2)
                           if start <= first <= last < stop), None)
        if containing is None:
            continue
        start, stop = containing
        keys = [max(start - 1, first - pad - 1), *frames[cluster], min(stop, last + pad + 1)]
        for i, column in enumerate(cluster):
            basis = np.zeros(len(keys))
            basis[i + 1] = 1.
            weights[:, column] = np.interp(time, keys, basis, left=0., right=0.) * shown
    return weights


def route_weights(route, observations, stations):
    old = np.asarray(route['points'])
    arc = np.r_[0., np.linalg.norm(np.diff(old, axis=0), axis=1).cumsum()]
    progress = np.asarray(route['progress'])
    sign = route.get('station_sign', 1)
    positions = [progress[m['frame']] + sign * (u - .5) * route['length']
                 for m, u in zip(observations, stations)]
    centers = np.unique(np.clip(positions, arc[0], arc[-1]))
    radius = max(route['length'] * .65, np.max(np.diff(arc)))
    kernel = np.maximum(0., 1. - (abs(arc[:, None] - centers) / radius)**2)**2
    kernel /= np.maximum(1., kernel.sum(1, keepdims=True))
    return old, arc, kernel


def fit_entity(actor, observations, request, bundle, strength, pad):
    kind = mode(actor)
    state = actor.get('deformation', {})
    poses = np.asarray(actor['entity_to_world'], dtype=float)
    times = bundle['times_s']
    views = request['views']
    target = next(t for t in request['targets'] if t['entity'] == actor['id'])
    scale = target['scale']
    frames = np.array(sorted({m['frame'] for m in observations}))
    n = len(times)
    shown = np.asarray(actor['renderable'], dtype=bool)
    temporal = time_weights(n, frames, shown, pad)
    stations = [state['landmarks'][m['landmark']]['station'] if m['landmark'] != 'root' else .5
                for m in observations]
    controls = None
    if kind in ('spline', 'route'):
        controls = np.asarray(state['controls'])
    if kind == 'route':
        old_path, old_arc, axis_weights = route_weights(state['route'], observations, stations)
        dimensions = 2
        directions = np.asarray(request['route_plane'])
        parameter_count = axis_weights.shape[1]
    else:
        planar = kind == 'spline' and 'ground_normal' in state
        dimensions = 2 if planar else 3
        directions = np.asarray(request['route_plane']) if planar else np.eye(3)
        parameter_count = len(frames)
        if kind == 'spline':
            pos = np.linspace(0., 1., controls.shape[1])
            centers = np.unique(stations)
            basis = np.maximum(0., 1. - (abs(pos[:, None] - centers) / .45)**2)**2
            if any(m['landmark'] == 'root' for m in observations) and len(centers) == 1:
                basis[:] = 1.
            parameter_count *= len(centers)
        else:
            basis = np.ones((1, 1))
    if kind in ('rigid', 'articulated'):
        base = poses[:, :3, 3]
    elif kind == 'spline':
        base = controls @ poses[:, :3, :3].transpose(0, 2, 1) + poses[:, None, :3, 3]

    def candidate(flat):
        spatial_count = parameter_count * dimensions
        delta = flat[:spatial_count].reshape(-1, dimensions) @ directions * scale
        if kind == 'route':
            route = dict(state['route'])
            path = old_path + axis_weights @ delta
            arc = np.r_[0., np.linalg.norm(np.diff(path, axis=0), axis=1).cumsum(0)]
            shift = temporal @ flat[spatial_count:] * scale
            progress = np.asarray(route['progress']) + shift
            route['progress'] = np.interp(progress, old_arc, arc).tolist()
            route['points'] = path.tolist()
            return route
        delta = np.einsum('tf,fkd,sk->tsd', temporal, delta.reshape(len(frames), -1, 3), basis)
        return base + (delta if kind == 'spline' else delta[:, 0])

    def anchor(value, frame, station):
        if kind == 'route':
            return linear_sample(evaluate_sweep(value, float(times[frame]), controls.shape[1]).numpy(), station)
        return linear_sample(value[frame], station) if kind == 'spline' else value[frame]

    def residual(flat):
        value = candidate(flat)
        terms = [.28 * flat]
        for row, station in zip(observations, stations):
            t = row['frame']
            view = views[row['canvas']]
            point = anchor(value, t, station)
            if view['kind'] == 'source':
                wh = np.asarray(bundle['depth'].shape[:0:-1])
                target = np.asarray(row['uv']) * wh
                terms.append((source_pixels(point, bundle, t) - target) / max(4., .03 * min(wh)))
            else:
                target = plane_coordinates(row['uv'], view)
                terms.append(.65 * (point @ np.asarray(view['basis']) - target) / scale)
        if kind == 'route':
            progress = np.asarray(value['progress'])
            terms.append(6. * np.minimum(0., np.diff(progress)) / scale)
            if n > 2:
                terms.append(.24 * np.diff(progress - state['route']['progress'], n=2) / scale)
        elif n > 2:
            delta = value - base
            terms.append((.24 * np.diff(delta, n=2, axis=0) / scale).ravel())
        if kind == 'spline' and state.get('reference_length'):
            old = np.linalg.norm(np.diff(base, axis=1), axis=-1).sum(1)
            new = np.linalg.norm(np.diff(value, axis=1), axis=-1).sum(1)
            terms.append(.8 * (new - old) / scale)
        return np.concatenate(terms)

    limit = .75
    n_parameters = parameter_count * dimensions + (len(frames) if kind == 'route' else 0)
    solution = least_squares(residual, np.zeros(n_parameters), bounds=(-limit, limit),
                             loss='soft_l1', max_nfev=25)
    value = candidate(solution.x * strength)
    updated = deepcopy(actor)
    if kind == 'route':
        if np.any(np.diff(value['progress']) < -1e-8):
            # Try the same spatial correction with the previously valid timing.
            flat = solution.x * strength
            flat[parameter_count * dimensions:] = 0.
            value = candidate(flat)
        if np.any(np.linalg.norm(np.diff(value['points'], axis=0), axis=1) <= 1e-8):
            raise ValueError('Route deformation collapsed a segment')
        updated['deformation']['route'] = value
        for t in np.flatnonzero(shown):
            root = evaluate_sweep(value, float(times[t]), controls.shape[1]).numpy()
            poses[t, :3, 3] = root[len(root)//2]
    elif kind == 'spline':
        world = (value - poses[:, None, :3, 3]) @ poses[:, :3, :3]
        updated['deformation']['controls'] = world.tolist()
    else:
        poses[:, :3, 3] = value
    updated['entity_to_world'] = poses.tolist()
    return updated
