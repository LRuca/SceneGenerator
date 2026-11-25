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
    if spec.get('occupancy', 'completed') not in ('completed', 'fully_visible', 'per_frame'):
        raise ValueError('Rigid occupancy must be completed, fully_visible or per_frame')
    if spec.get('occupancy') == 'per_frame':
        complete = spec.get('complete_frames')
        if (not isinstance(complete, list) or complete != sorted(set(complete))
                or any(type(t) is not int or not 0 <= t < len(shown) or not shown[t] for t in complete)
                or not spec.get('complete_evidence')):
            raise ValueError('Per-frame occupancy needs ordered visible complete frames and their evidence')
    elif 'complete_frames' in spec:
        raise ValueError('Complete frames are only read with per_frame occupancy')
    truncated = spec.get('truncated_sides', [])
    if (not isinstance(truncated, list) or any(
            not isinstance(item, dict) or type(item.get('frame')) is not int or not 0 <= item['frame'] < len(shown)
            or not shown[item['frame']] or item.get('side') not in ('left', 'top', 'right', 'bottom')
            or not item.get('evidence') for item in truncated)):
        raise ValueError('Truncated sides need a visible frame, a box side and evidence')
    keys = spec.get('keys', [])
    frames = [key['frame'] for key in keys]
    if (not frames or frames != sorted(set(frames))
            or any(type(t) is not int or not 0 <= t < len(shown) or not shown[t] for t in frames)):
        raise ValueError('Rigid pose needs ordered visible source frames')
    for key in keys:
        local = np.asarray([p['local'] for p in key['points']], float)
        uv = np.asarray([p['uv'] for p in key['points']], float)
        if 'sparse' in key and type(key['sparse']) is not bool:
            raise ValueError('Sparse key flag must be a boolean')
        if (len(local) < (3 if key.get('sparse') else 4) or local.shape != (len(local), 3)
                or uv.shape != (len(local), 2)
                or not np.isfinite(local).all() or not np.isfinite(uv).all()
                or np.any(np.abs(local) > .5) or np.any((uv < 0) | (uv > 1))
                or np.linalg.matrix_rank(local - local.mean(0)) < 2
                or len(np.unique(local, axis=0)) != len(local) or not key.get('evidence')):
            raise ValueError('Rigid pose key needs four (three when sparse) distinct visible, noncollinear correspondences')
        if any('weight' in p and not (isinstance(p['weight'], (int, float)) and 0 < p['weight'] <= 1)
               for p in key['points']):
            raise ValueError('Rigid pose point weight must be in (0, 1]')
    anchors = spec.get('anchors', [])
    anchor_frames = [anchor['frame'] for anchor in anchors]
    if (anchor_frames != sorted(set(anchor_frames)) or set(anchor_frames) & set(frames)
            or any(type(t) is not int or not 0 <= t < len(shown) or not shown[t] for t in anchor_frames)):
        raise ValueError('Rigid anchors need ordered visible frames distinct from the keys')
    for anchor in anchors:
        local = np.asarray([p['local'] for p in anchor['points']], float)
        uv = np.asarray([p['uv'] for p in anchor['points']], float)
        if (not len(local) or local.shape != (len(local), 3) or uv.shape != (len(local), 2)
                or not np.isfinite(local).all() or not np.isfinite(uv).all()
                or np.any(np.abs(local) > .5) or np.any((uv < 0) | (uv > 1))
                or len(np.unique(local, axis=0)) != len(local) or not anchor.get('evidence')):
            raise ValueError('Rigid anchor needs distinct visible correspondences with evidence')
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


def envelope_error(envelope, box, inside):
    """Signed box error (x0, y0, x1, y1). `inside` is one flag or one flag per side; on an
    open side only a proxy that stops short of the observed edge is penalised, so the
    projection may extend past a truncated edge (image border or occluder) but not fall inside it."""
    error = np.asarray(envelope, float) - box
    one_sided = np.concatenate([np.maximum(error[..., :2], 0), np.minimum(error[..., 2:], 0)], axis=-1)
    return np.where(np.broadcast_to(np.asarray(inside, bool), error.shape), one_sided, error)


def truncated_sides(spec, mask, shown, h, w, margin=1):
    """Per-frame open box sides: mask sides on the image border plus compiler-listed occluder sides."""
    sides = np.zeros((len(shown), 4), dtype=bool)
    if mask is not None:
        for t in np.flatnonzero(shown):
            y, x = np.where(mask[t])
            if len(x):
                sides[t] = [x.min() <= margin, y.min() <= margin, x.max() >= w-1-margin, y.max() >= h-1-margin]
    for item in spec.get('truncated_sides', []):
        sides[item['frame'], ['left', 'top', 'right', 'bottom'].index(item['side'])] = True
    return sides


def fit_pose(spec, a, boxes, centers, size, rotation, shown, *, mask=None, rgb=None, workdir=None):
    """Landmarks resolve shape and orientation at sparse keys, then boxes follow translation."""
    import cv2

    _, h, w = a['depth'].shape
    image_scale = max(h, w)
    keys = spec['keys']
    frames = np.array([key['frame'] for key in keys])
    camera = np.linalg.inv(a['c2w'])
    dense = np.zeros(len(shown), dtype=bool)
    # per_frame: the compiler lists frames whose mask is the whole silhouette;
    # the other visible frames only require the proxy to contain the visible mask.
    per_frame = spec.get('occupancy') == 'per_frame'
    contain = np.zeros(len(shown), dtype=bool)
    listed = np.zeros(len(shown), dtype=bool)
    if per_frame:
        listed[spec['complete_frames']] = True
    source_boxes = boxes
    # A side cut by the image border or a listed occluder is open in every option:
    # the proxy must reach at least the observed edge there and may extend past it.
    open_sides = truncated_sides(spec, mask, shown, h, w)
    if spec.get('occupancy') in ('fully_visible', 'per_frame') and mask is not None:
        boxes = boxes.copy()
        for t in np.flatnonzero(shown):
            y, x = np.where(mask[t])
            if not len(x):
                continue
            inner = min(x.min(), y.min(), w-1-x.max(), h-1-y.max()) > 0
            # A listed complete frame may be cut by the border or an occluder; its cut
            # sides are open below, the others are dense silhouette evidence.
            if listed[t] if per_frame else inner:
                boxes[t] = np.r_[x.min(), y.min(), x.max(), y.max()]
                dense[t] = True
            elif per_frame:
                boxes[t] = np.r_[x.min(), y.min(), x.max(), y.max()]
                contain[t] = True
    contain = contain[:, None] | open_sides
    up = rotation[:, 1]
    scene_scale = np.median(np.linalg.norm(centers[shown] - a['c2w'][shown, :3, 3], axis=1))
    local = [np.asarray([p['local'] for p in key['points']]) for key in keys]
    pixels = [np.asarray([p['uv'] for p in key['points']]) * [w, h] - .5 for key in keys]
    # A well-observed pair far apart along the local longitudinal axis directly
    # constrains heading and pitch in the image, even for a planar landmark set.
    axis_pairs = []
    for points, uv, key in zip(local, pixels, keys):
        eligible = []
        for left, right in itertools.combinations(range(len(points)), 2):
            offset = np.abs(points[right] - points[left])
            distance = np.linalg.norm(uv[right] - uv[left])
            weights = [key['points'][j].get('weight', 1.) for j in (left, right)]
            if offset[0] >= .4 and max(offset[1:]) < .05 and distance >= 4 and min(weights) >= 1:
                eligible.append((distance, left, right))
        axis_pairs.append(max(eligible)[1:] if eligible else None)

    def axis_error(estimate, uv, pair):
        if pair is None:
            return np.empty(0)
        left, right = pair
        return ((estimate[right] - estimate[left]) - (uv[right] - uv[left])) / image_scale

    # Points on parts that move relative to the body (a rider's head) carry a weight below one.
    point_weight = [np.repeat(np.asarray([p.get('weight', 1.) for p in key['points']], float), 2) for key in keys]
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

    sparse = np.array([bool(key.get('sparse')) for key in keys])
    candidates = []
    initial = []
    for t, points, uv, few, pair in zip(frames, local, pixels, sparse, axis_pairs):
        options = [(centers[t], rotation)]
        solvers = [cv2.SOLVEPNP_SQPNP]
        if len(points) == 3:
            # Three points admit up to four poses; all are kept and the envelope,
            # upright guidance and temporal continuity choose between them.
            solvers.append(cv2.SOLVEPNP_P3P)
        elif np.linalg.matrix_rank(points-points.mean(0)) == 2:
            solvers.append(cv2.SOLVEPNP_IPPE)
        for solver in solvers:
            try:
                _, vectors, offsets = cv2.solvePnPGeneric(
                    np.ascontiguousarray(points * size0, dtype=float), np.ascontiguousarray(uv),
                    a['K'][t].astype(float), None, flags=solver)[:3]
            except cv2.error:
                continue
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
            cost = np.mean(errors**2) + np.sum(behind**2) + np.sum(axis_error(estimate, uv, pair)**2)
            if few:
                envelope = image((corners*size0) @ basis.T + root, t)[0]
                cost += .5*np.mean((envelope_error(np.r_[envelope.min(0), envelope.max(0)], boxes[t],
                                                   contain[t])/image_scale)**2)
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
        for t, points, uv, c, basis, pw, pair in zip(frames, local, pixels, roots, bases, point_weight, axis_pairs):
            predicted, depth = image((points * shape) @ basis.T + c, t)
            terms.extend((((predicted - uv) / image_scale).ravel() * pw,
                          np.minimum(depth / scene_scale - .01, 0.),
                          2 * axis_error(predicted, uv, pair)))
        # The local landmarks can span a small fraction of the object.
        # Keep the shared dimensions and pose consistent with the full
        # image envelope while they are still adjustable.
        offsets = corners * shape
        for t, c, basis in zip(frames, roots, bases):
            uv, depth = image(offsets @ basis.T + c, t)
            envelope = np.r_[uv.min(0), uv.max(0)]
            terms.extend((envelope_error(envelope, boxes[t], contain[t]) / image_scale * (.95 if dense[t] else .55),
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

    seed_weight = np.full(len(shown), .1)
    sfm_report = None
    if spec.get('object_sfm') and rgb is not None and workdir is not None and mask is not None:
        sfm_report = _object_sfm(spec, a, rgb, mask, workdir, shown, frames, bases, roots, local, pixels,
                                 point_weight, shape, image, image_scale, rotations, seed, orientation_source,
                                 seed_weight)
    offsets = np.einsum('nij,pj->npi', rotations, corners * shape)
    smooth = shown[:-2] & shown[1:-1] & shown[2:]
    anchors = spec.get('anchors', [])
    anchor_frames = np.array([anchor['frame'] for anchor in anchors], dtype=int)
    anchor_local = [np.asarray([p['local'] for p in anchor['points']]) for anchor in anchors]
    anchor_pixels = [np.asarray([p['uv'] for p in anchor['points']]) * [w, h] - .5 for anchor in anchors]
    anchor_weight = [np.repeat(np.asarray([p.get('weight', 1.) for p in anchor['points']], float), 2)
                     for anchor in anchors]

    def track(dense, contain, boxes, held=None):
        """Screen-space translation of every frame; held drops one key's landmarks for validation."""
        use = [i for i in range(len(frames)) if i != held]
        weights = seed_weight.copy()
        weights[frames[use]] = 1.5
        # A complete silhouette is dense evidence for screen-space translation.
        # It can override noisy offsets from sparse texture anchors or 3-D depth.
        use_dense = dense.any()
        world_smooth = 1.0 if use_dense else .5
        envelope_weight = np.where(dense, 2., 1.)
        landmark_weight = np.where(dense[frames], .22, 1.)
        if use_dense:
            weights[frames[use]] = .5

        def translation_residual(flat):
            center = flat.reshape(-1, 3)
            uv = project(offsets + center[:, None], a)
            envelope = np.c_[uv.min(1), uv.max(1)]
            screen = (envelope-boxes)/image_scale
            inside = np.c_[np.maximum(screen[:, :2], 0), np.minimum(screen[:, 2:], 0)]
            screen = np.where(contain, inside, screen)
            error = np.c_[screen*envelope_weight[:, None], (center-seed)/scene_scale*weights[:, None]]
            delta = np.diff(center, n=2, axis=0) / scene_scale
            landmarks = [((image((local[i]*shape)@bases[i].T + center[frames[i]], frames[i])[0] - pixels[i])
                          / image_scale).ravel() * landmark_weight[i] * point_weight[i] for i in use]
            landmarks += [((image((points*shape)@rotations[t].T + center[t], t)[0] - uv) / image_scale).ravel()
                          * (.22 if dense[t] else .6) * aw
                          for t, points, uv, aw in zip(anchor_frames, anchor_local, anchor_pixels, anchor_weight)]
            terms = [(error*shown[:, None]).ravel(), (delta*smooth[:, None]*world_smooth).ravel()]
            if use_dense:
                closed = dense & ~contain.any(1)
                observed = closed[:-2] & closed[1:-1] & closed[2:]
                screen_error = (envelope[:, :2]+envelope[:, 2:]-boxes[:, :2]-boxes[:, 2:])/(2*image_scale)
                terms.append((np.diff(screen_error, n=2, axis=0)*observed[:, None]*2.).ravel())
            return np.concatenate(terms + landmarks)

        stable_rows = len(shown)*7+max(0, len(shown)-2)*3
        extra = max(0, len(shown)-2)*2 if use_dense else 0
        rows = [(frames[i], len(local[i])) for i in use] + [(t, len(p)) for t, p in zip(anchor_frames, anchor_local)]
        sparsity = lil_matrix((stable_rows+extra+2*sum(n for _, n in rows), len(shown)*3), dtype=int)
        sparsity[:stable_rows] = _sparsity(len(shown), 0, 3, 7)
        for i in range(extra//2):
            sparsity[stable_rows+2*i:stable_rows+2*i+2, 3*i:3*i+9] = 1
        start = stable_rows+extra
        for t, count in rows:
            stop = start+2*count
            sparsity[start:stop, 3*t:3*t+3] = 1
            start = stop
        tracking = least_squares(translation_residual, seed.ravel(), jac_sparsity=sparsity.tocsr(),
                                 max_nfev=45, loss='soft_l1', f_scale=.025)
        return tracking.x.reshape(-1, 3), tracking.nfev

    def key_error(result, i):
        t = frames[i]
        error = (image((local[i]*shape)@bases[i].T + result[t], t)[0]-pixels[i]).ravel()
        return float(np.sqrt(np.average(error**2, weights=point_weight[i])))

    selection = None
    if per_frame and dense.any() and len(frames) >= 3:
        # Choose between complete-silhouette tracking and the plain envelope by
        # leave-one-key-out landmark reprojection: only source annotations are used.
        options = dict(per_frame=(dense, contain, boxes),
                       envelope=(np.zeros_like(dense), open_sides.copy(), source_boxes))
        scores = {name: [key_error(track(*option, held=i)[0], i) for i in range(len(frames))]
                  for name, option in options.items()}
        chosen = 'per_frame' if np.median(scores['per_frame']) <= np.median(scores['envelope']) else 'envelope'
        selection = dict(chosen=chosen, policy='median leave-one-key-out landmark reprojection px',
                         held_out_px={k: [round(v, 2) for v in vals] for k, vals in scores.items()})
        dense, contain, boxes = options[chosen]
    result, nfev = track(dense, contain, boxes)
    errors = [key_error(result, i) for i in range(len(frames))]
    return result, shape, rotations, dict(
        policy='shared rigid dimensions, full envelope and visible landmark reprojection, visible-span SO(3) interpolation',
        keyframes=frames.tolist(), key_rms_px=errors, evaluations=fit.nfev,
        orientation_source=orientation_source.tolist(), front_axis=spec.get('front_axis'),
        source_points_uv={str(key['frame']): [point['uv'] for point in key['points']] for key in keys},
        translation_evaluations=nfev, complete_mask_frames=np.flatnonzero(dense).tolist(),
        contained_mask_frames=np.flatnonzero(contain.all(1)).tolist(),
        truncated_side_frames={str(t): [n for n, o in zip(('left', 'top', 'right', 'bottom'), open_sides[t]) if o]
                               for t in np.flatnonzero(open_sides.any(1))}, occupancy_selection=selection,
        object_sfm=sfm_report, sparse_keyframes=frames[sparse].tolist(), anchor_frames=anchor_frames.tolist(),
        unkeyed_visible_spans=[int(span.start) for span in visible_spans(shown)
                               if not np.any((frames >= span.start) & (frames < span.stop))])


def _object_sfm(spec, a, rgb, mask, workdir, shown, frames, bases, roots, local, pixels, point_weight, shape,
                image, image_scale, rotations, seed, orientation_source, seed_weight):
    """Replace key interpolation by per-frame object SfM poses when held-out keys favour it."""
    from .object_sfm import align, register

    poses, report = register(rgb, mask & shown[:, None, None], a['K'], workdir)
    need = max(5, int(np.ceil(.3*shown.sum())))
    report['required_frames'] = need
    if len(poses) < need:
        report['chosen'] = 'interpolation'
        report['reason'] = 'too few registered frames'
        return report

    def error(i, rot, center):
        t = frames[i]
        uv = image((local[i]*shape) @ rot.T + center, t)[0]
        e = ((uv-pixels[i])).ravel()
        return float(np.sqrt(np.average(e**2, weights=point_weight[i])))

    def interpolate(i, others):
        ts = frames[others]
        t = np.clip(frames[i], ts[0], ts[-1])
        rot = Slerp(ts, Rotation.from_matrix(bases[others]))([t]).as_matrix()[0]
        center = np.array([np.interp(t, ts, axis) for axis in roots[others].T])
        return rot, center

    keyed = [i for i in range(len(frames)) if int(frames[i]) in poses]
    if len(frames) >= 3:
        scores = dict(sfm=[], interpolation=[])
        for i in keyed:
            others = np.array([j for j in range(len(frames)) if j != i])
            fit = align(poses, a['c2w'], frames[others], bases[others], roots[others])
            if fit is None:
                continue
            t = int(frames[i])
            scores['sfm'].append(error(i, fit['rot'][t], fit['center'][t]))
            scores['interpolation'].append(error(i, *interpolate(i, others)))
        if not scores['sfm']:
            report.update(chosen='interpolation', reason='too few registered keys')
            return report
        chosen = 'sfm' if np.median(scores['sfm']) <= np.median(scores['interpolation']) else 'interpolation'
        report.update(policy='median leave-one-key-out landmark reprojection px',
                      held_out_px={k: [round(v, 2) for v in vals] for k, vals in scores.items()})
    else:
        fit = align(poses, a['c2w'], frames, bases, roots)
        chosen = 'sfm' if fit is not None and max(fit['spread_deg']) < 10 else 'interpolation'
        report.update(policy='two keys: basis agreement under 10 degrees',
                      spread_deg=None if fit is None else fit['spread_deg'])
    report['chosen'] = chosen
    if chosen != 'sfm':
        return report
    fit = align(poses, a['c2w'], frames, bases, roots)
    report.update(scale=fit['scale'], basis_spread_deg=[round(v, 2) for v in fit['spread_deg']])
    registered = sorted(t for t in poses if shown[t])
    for t in registered:
        rotations[t] = fit['rot'][t]
        seed[t] = fit['center'][t]
        seed_weight[t] = 1.
        orientation_source[t] = 'object_sfm'
    for span in visible_spans(shown):
        anchors = [t for t in registered if span.start <= t < span.stop]
        if len(anchors) < 1:
            continue
        indices = np.array([t for t in range(span.start, span.stop) if t not in poses])
        if not len(indices):
            continue
        if len(anchors) == 1:
            rotations[indices] = rotations[anchors[0]]
        else:
            rotations[indices] = Slerp(anchors, Rotation.from_matrix(rotations[anchors]))(
                np.clip(indices, anchors[0], anchors[-1])).as_matrix()
    for i in range(len(frames)):  # source keys keep their landmark-solved rotation
        rotations[frames[i]] = bases[i]
        orientation_source[frames[i]] = 'source_key'
    return report
