"""Fit a moving rigid envelope from source landmarks and a shared scale prior."""
import itertools

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation, Slerp

from .temporal_occupancy import _sparsity, project, visible_spans


def validate_pose(spec, shown):
    if 'front_axis' in spec and spec['front_axis'] not in ('+x', '-x', '+y', '-y', '+z', '-z'):
        raise ValueError('Rigid front axis must be a signed local axis')
    if 'upright' in spec and type(spec['upright']) is not bool:
        raise ValueError('Upright guidance must be a boolean')
    if spec.get('occupancy', 'completed') not in ('completed', 'fully_visible'):
        raise ValueError('Rigid occupancy must be completed or fully_visible')
    keys = spec.get('keys', [])
    frames = [key['frame'] for key in keys]
    if (not frames or frames != sorted(set(frames))
            or any(type(t) is not int or not 0 <= t < len(shown) or not shown[t] for t in frames)):
        raise ValueError('Rigid pose needs ordered visible source frames')
    for key in keys:
        local = np.asarray([p['local'] for p in key['points']], float)
        uv = np.asarray([p['uv'] for p in key['points']], float)
        if (len(local) < 4 or local.shape != (len(local), 3) or uv.shape != (len(local), 2)
                or not np.isfinite(local).all() or not np.isfinite(uv).all()
                or np.any(np.abs(local) > .5) or np.any((uv < 0) | (uv > 1))
                or np.linalg.matrix_rank(local - local.mean(0)) < 2
                or len(np.unique(local, axis=0)) != len(local) or not key.get('evidence')):
            raise ValueError('Rigid pose key needs four distinct visible, noncollinear correspondences')
    if 'size_ratio' in spec:
        ratio = np.asarray(spec['size_ratio'], float)
        if ratio.shape != (3,) or not np.isfinite(ratio).all() or np.any(ratio <= 0) or not spec.get('size_evidence'):
            raise ValueError('Rigid size ratio needs three positive values and source evidence')
    names = set()
    for part in spec.get('parts', []):
        center, size = np.asarray(part['center'], float), np.asarray(part['size'], float)
        if (not part.get('id') or part['id'] in names or center.shape != (3,) or size.shape != (3,)
                or not np.isfinite(np.r_[center, size]).all() or np.any(size <= 0)
                or np.any(abs(center) + size / 2 > .500001)):
            raise ValueError('Rigid box parts need distinct names and must fit the shared envelope')
        names.add(part['id'])


def fit_pose(spec, a, boxes, centers, size, rotation, shown, *, mask=None):
    """Landmarks resolve shape and orientation at sparse keys, then boxes follow translation."""
    import cv2

    _, h, w = a['depth'].shape
    image_scale = max(h, w)
    keys = spec['keys']
    frames = np.array([key['frame'] for key in keys])
    camera = np.linalg.inv(a['c2w'])
    dense = np.zeros(len(shown), dtype=bool)
    if spec.get('occupancy') == 'fully_visible' and mask is not None:
        boxes = boxes.copy()
        for t in np.flatnonzero(shown):
            y, x = np.where(mask[t])
            if len(x) and min(x.min(), y.min(), w-1-x.max(), h-1-y.max()) > 0:
                boxes[t] = np.r_[x.min(), y.min(), x.max(), y.max()]
                dense[t] = True
    up = rotation[:, 1]
    scene_scale = np.median(np.linalg.norm(centers[shown] - a['c2w'][shown, :3, 3], axis=1))
    local = [np.asarray([p['local'] for p in key['points']]) for key in keys]
    pixels = [np.asarray([p['uv'] for p in key['points']]) * [w, h] - .5 for key in keys]
    unit_corners = np.array(list(itertools.product([-.5, .5], repeat=3)))
    parts = spec.get('parts', [])
    corners = (np.concatenate([np.asarray(part['center']) + unit_corners*np.asarray(part['size'])
                               for part in parts]) if parts else unit_corners)
    size0 = np.asarray(size)
    if 'size_ratio' in spec:
        ratio = np.asarray(spec['size_ratio'])
        size0 = ratio * (size0.max() / ratio.max())

    def image(world, t):
        xyz = world @ camera[t, :3, :3].T + camera[t, :3, 3]
        uv = xyz @ a['K'][t].T
        return uv[:, :2] / np.maximum(xyz[:, 2:], 1e-6), xyz[:, 2]

    candidates = []
    initial = []
    for t, points, uv in zip(frames, local, pixels):
        _, vectors, offsets = cv2.solvePnPGeneric(
            np.ascontiguousarray(points * size0, dtype=float), np.ascontiguousarray(uv),
            a['K'][t].astype(float), None, flags=cv2.SOLVEPNP_SQPNP)[:3]
        options = [(centers[t], rotation)]
        for vector, offset in zip(vectors, offsets):
            root = a['c2w'][t, :3, :3] @ offset.ravel() + a['c2w'][t, :3, 3]
            basis = a['c2w'][t, :3, :3] @ Rotation.from_rotvec(vector.ravel()).as_matrix()
            if np.isfinite(root).all() and np.isfinite(basis).all():
                options.append((root, basis))
        if np.linalg.matrix_rank(points-points.mean(0)) == 2:
            _, vectors, offsets = cv2.solvePnPGeneric(
                np.ascontiguousarray(points * size0, dtype=float), np.ascontiguousarray(uv),
                a['K'][t].astype(float), None, flags=cv2.SOLVEPNP_IPPE)[:3]
            for vector, offset in zip(vectors or (), offsets or ()):
                root = a['c2w'][t, :3, :3] @ offset.ravel() + a['c2w'][t, :3, 3]
                basis = a['c2w'][t, :3, :3] @ Rotation.from_rotvec(vector.ravel()).as_matrix()
                if np.isfinite(root).all() and np.isfinite(basis).all():
                    options.append((root, basis))
        costs = []
        for root, basis in options:
            estimate, depth = image((points*size0) @ basis.T + root, t)
            errors = ((estimate-uv)/image_scale).ravel()
            behind = np.maximum(.01-depth/scene_scale, 0)
            cost = np.mean(errors**2) + np.sum(behind**2)
            if spec.get('upright'):
                cost += .008*max(.65-up@basis[:, 1], 0)**2
                cost += .004*(up@basis[:, 2])**2
            costs.append(cost)
        candidates.append((options, np.array(costs)))
    neighbor = np.flatnonzero([shown[left:right+1].all() for left, right in zip(frames[:-1], frames[1:])])
    scores = []
    parents = []
    for i, (options, cost) in enumerate(candidates):
        if i and i-1 in neighbor:
            previous = np.stack([basis for _, basis in candidates[i-1][0]])
            current = np.stack([basis for _, basis in options])
            delta = np.swapaxes(previous, 1, 2)[:, None] @ current[None]
            turns = Rotation.from_matrix(delta.reshape(-1, 3, 3)).magnitude().reshape(delta.shape[:2])
            pair = scores[-1][:, None]+.004*turns**2/(frames[i]-frames[i-1])
            parents.append(pair.argmin(0))
            scores.append(cost+pair.min(0))
        else:
            parents.append(None)
            scores.append(cost)
    choice = None
    for i in reversed(range(len(frames))):
        choice = int(np.argmin(scores[i])) if choice is None else choice
        root, basis = candidates[i][0][choice]
        initial.append(np.r_[(root-centers[frames[i]])/scene_scale, Rotation.from_matrix(basis).as_rotvec()])
        choice = int(parents[i][choice]) if parents[i] is not None else None
    initial.reverse()

    def decode(value):
        shape = size0 * np.exp(value[:3])
        state = value[3:].reshape(-1, 6)
        roots = centers[frames] + state[:, :3] * scene_scale
        bases = Rotation.from_rotvec(state[:, 3:]).as_matrix()
        return shape, roots, bases

    def residual(value):
        shape, roots, bases = decode(value)
        terms = []
        for t, points, uv, c, basis in zip(frames, local, pixels, roots, bases):
            predicted, depth = image((points * shape) @ basis.T + c, t)
            terms.extend((((predicted - uv) / image_scale).ravel(),
                          np.minimum(depth / scene_scale - .01, 0.)))
        # The local landmarks can span a small fraction of the object.
        # Keep the shared dimensions and pose consistent with the full
        # image envelope while they are still adjustable.
        offsets = corners * shape
        for t, c, basis in zip(frames, roots, bases):
            uv, depth = image(offsets @ basis.T + c, t)
            envelope = np.r_[uv.min(0), uv.max(0)]
            terms.extend(((envelope-boxes[t]) / image_scale * (.95 if dense[t] else .55),
                          np.minimum(depth / scene_scale - .01, 0.)))
        if spec.get('upright'):
            upright = up @ bases
            terms.extend((.17*np.minimum(upright[:, 1]-.65, 0), .075*upright[:, 2]))
        prior = value[:3] * .015
        if 'size_ratio' in spec:
            prior = np.r_[prior, (value[:3] - value[:3].mean()) * .12]
        terms.extend((prior, value[3:].reshape(-1, 6)[:, :3].ravel() * .06))
        # A skinny planar face admits nearly indistinguishable PnP branches.
        # Prefer a continuous branch in each visible span when the data permits.
        if len(neighbor):
            relative = bases[neighbor].transpose(0, 2, 1) @ bases[neighbor+1]
            changes = Rotation.from_matrix(relative).as_rotvec()
            terms.append((changes * .04 / np.sqrt(np.diff(frames)[neighbor, None])).ravel())
        return np.concatenate(terms)

    x0 = np.r_[np.zeros(3), np.ravel(initial)]
    bounds = (np.r_[np.full(3, -2.), np.full(len(x0)-3, -np.inf)],
              np.r_[np.full(3, 2.), np.full(len(x0)-3, np.inf)])
    fit = least_squares(residual, x0, bounds=bounds, max_nfev=120, loss='soft_l1', f_scale=.015)
    shape, roots, bases = decode(fit.x)
    rotations = np.broadcast_to(rotation, (len(shown), 3, 3)).copy()
    seed = centers.copy()
    orientation_source = np.full(len(shown), "initial", dtype=object)
    orientation_source[~shown] = "unseen"
    for span in visible_spans(shown):
        indices = np.arange(span.start, span.stop)
        keep = (frames >= span.start) & (frames < span.stop)
        if not keep.any():
            continue
        ts = frames[keep]
        rotations[span] = bases[keep][0] if len(ts) == 1 else Slerp(
            ts, Rotation.from_matrix(bases[keep]))(np.clip(indices, ts[0], ts[-1])).as_matrix()
        orientation_source[indices] = "held_key"
        orientation_source[ts[0]:ts[-1]+1] = "interpolated"
        orientation_source[ts] = "source_key"
        delta = roots[keep] - centers[ts]
        seed[span] += np.stack([np.interp(indices, ts, axis) for axis in delta.T], axis=1)

    offsets = np.einsum('nij,pj->npi', rotations, corners * shape)
    weights = np.full(len(shown), .1)
    weights[frames] = 1.5
    smooth = shown[:-2] & shown[1:-1] & shown[2:]
    point_count = sum(len(points) for points in local)
    # A complete silhouette is dense evidence for screen-space translation.
    # It can override noisy offsets from sparse texture anchors or 3-D depth.
    use_dense = dense.any()
    world_smooth = 1.0 if use_dense else .5
    envelope_weight = np.where(dense, 2., 1.)
    landmark_weight = np.where(dense[frames], .22, 1.)
    if use_dense:
        weights[frames] = .5

    def translation_residual(flat):
        center = flat.reshape(-1, 3)
        uv = project(offsets + center[:, None], a)
        envelope = np.c_[uv.min(1), uv.max(1)]
        error = np.c_[(envelope-boxes)/image_scale*envelope_weight[:, None],
                      (center-seed)/scene_scale*weights[:, None]]
        delta = np.diff(center, n=2, axis=0) / scene_scale
        landmarks = [((image((points*shape)@basis.T + center[t], t)[0] - uv) / image_scale).ravel()
                     for t, points, uv, basis in zip(frames, local, pixels, bases)]
        terms = [(error*shown[:, None]).ravel(), (delta*smooth[:, None]*world_smooth).ravel()]
        if use_dense:
            observed = dense[:-2] & dense[1:-1] & dense[2:]
            screen_error = (envelope[:, :2]+envelope[:, 2:]-boxes[:, :2]-boxes[:, 2:])/(2*image_scale)
            terms.append((np.diff(screen_error, n=2, axis=0)*observed[:, None]*2.).ravel())
        return np.concatenate(terms + [error*weight for error, weight in zip(landmarks, landmark_weight)])

    stable_rows = len(shown)*7+max(0, len(shown)-2)*3
    extra = max(0, len(shown)-2)*2 if use_dense else 0
    sparsity = lil_matrix((stable_rows+extra+2*point_count, len(shown)*3), dtype=int)
    sparsity[:stable_rows] = _sparsity(len(shown), 0, 3, 7)
    for i in range(extra//2):
        sparsity[stable_rows+2*i:stable_rows+2*i+2, 3*i:3*i+9] = 1
    start = stable_rows+extra
    for t, points in zip(frames, local):
        stop = start+2*len(points)
        sparsity[start:stop, 3*t:3*t+3] = 1
        start = stop
    tracking = least_squares(translation_residual, seed.ravel(),
                             jac_sparsity=sparsity.tocsr(),
                             max_nfev=45, loss='soft_l1', f_scale=.025)
    result = tracking.x.reshape(-1, 3)
    errors = [float(np.sqrt(np.mean((image((p*shape)@r.T + result[t], t)[0]-uv)**2)))
              for t, p, uv, r in zip(frames, local, pixels, bases)]
    return result, shape, rotations, dict(
        policy='shared rigid dimensions, full envelope and visible landmark reprojection, visible-span SO(3) interpolation',
        keyframes=frames.tolist(), key_rms_px=errors, evaluations=fit.nfev,
        orientation_source=orientation_source.tolist(), front_axis=spec.get('front_axis'),
        source_points_uv={str(key['frame']): [point['uv'] for point in key['points']] for key in keys},
        translation_evaluations=tracking.nfev, complete_mask_frames=np.flatnonzero(dense).tolist(),
        unkeyed_visible_spans=[int(span.start) for span in visible_spans(shown)
                               if not np.any((frames >= span.start) & (frames < span.stop))])
