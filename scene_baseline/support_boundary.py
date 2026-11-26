"""Verify a static support boundary across separate source views."""
from collections import defaultdict

import cv2
import numpy as np
from scipy.spatial import cKDTree


def observations(rows, frames):
    """Normalize source polylines. A row may trace a visible fragment of a segment."""
    accepted = []
    if not isinstance(rows, list):
        return accepted
    for row in rows[:48]:
        if not isinstance(row, dict):
            continue
        name, frame, side = (row.get(key) for key in ('id', 'frame', 'support_side'))
        witness = row.get('evidence')
        if (not isinstance(name, str) or not name.strip() or type(frame) is not int or frame not in frames
                or side not in ('left', 'right') or not isinstance(witness, str) or not witness.strip()):
            continue
        try:
            points = np.asarray(row.get('points'), float)
        except (TypeError, ValueError):
            continue
        if (points.ndim != 2 or points.shape[1] != 2 or not 4 <= len(points) <= 48
                or not np.isfinite(points).all() or np.any((points < 0.) | (points > 1.))
                or np.any(np.linalg.norm(np.diff(points, axis=0), axis=1) < 1e-6)):
            continue
        accepted.append(dict(id=name.strip()[:80], frame=frame, support_side=side,
                             evidence=witness.strip()[:600], points=points.tolist()))
    return accepted


def visible_fragments(row, arrays, excluded):
    from .structure_refinement import lift

    frame = row['frame']
    depth = arrays['depth'][frame]
    blocked = excluded[frame]
    h, w = depth.shape
    points = np.asarray(row['points']) * [w, h] - .5
    delta = np.diff(points, axis=0)
    lengths = np.r_[0., np.linalg.norm(delta, axis=1).cumsum()]
    if lengths[-1] < 16.:
        return []
    distance = np.linspace(0., lengths[-1], min(384, max(9, int(lengths[-1] / 3))))
    pixels = np.column_stack([np.interp(distance, lengths, axis) for axis in points.T])
    tangent = np.gradient(pixels, axis=0)
    inward = tangent[:, ::-1] * [-1., 1.]
    inward /= np.linalg.norm(inward, axis=1, keepdims=True).clip(1e-8)
    if row['support_side'] == 'left':
        inward *= -1.
    step = max(3., .008 * min(w, h))
    valid = np.ones(len(pixels), bool)
    for uv in (pixels, pixels + step * inward):
        ix = uv.round().astype(int)
        valid &= ((ix >= 0) & (ix < [w, h])).all(axis=1)
        x, y = ix.clip(0, [w - 1, h - 1]).T
        valid &= ~blocked[y, x]
    values = depth[y, x]
    valid &= np.isfinite(values) & (values > 0.)
    indices = np.flatnonzero(valid)
    runs = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
    result = []
    for run in runs:
        if len(run) < 7:
            continue
        uv = pixels[run]
        normals = inward[run]
        world = lift(uv, values[run], arrays, frame)
        step_world = lift(uv + step * normals, values[run], arrays, frame) - world
        result.append(dict(frame=frame, pixels=uv, normals=normals, world=world, inward=step_world))
    return result


def heldout_support(fragment, visible, arrays, tolerance):
    t = visible['frame']
    origin = arrays['c2w'][t, :3, 3]
    rotation = arrays['c2w'][t, :3, :3]
    K = arrays['K'][t]

    def project(points):
        local = (points - origin) @ rotation
        projected = local @ K.T
        return projected[:, :2] / projected[:, 2:].clip(1e-8), local[:, 2]

    xy, depth = project(fragment['world'])
    direction = project(fragment['world'] + fragment['inward'])[0] - xy
    direction /= np.linalg.norm(direction, axis=1, keepdims=True).clip(1e-8)
    error, nearest = cKDTree(visible['pixels']).query(xy)
    facing = np.sum(visible['normals'][nearest] * direction, axis=1)
    matched = (depth > 0.) & (error <= tolerance) & (facing >= .6)
    covered = len(np.unique(nearest[matched]))
    if (int(matched.sum()) < max(7, .22 * len(xy))
            or covered < max(6, .22 * len(visible['pixels']))):
        return np.zeros(len(xy), bool)
    return matched


def fit_boundaries(rows, arrays, masks):
    """Keep continuous runs of source rays that reproject with the same inside side."""
    n, h, w = arrays['depth'].shape
    tolerance = max(3., .012 * min(w, h))
    groups = defaultdict(list)
    kernel = np.ones((7, 7), np.uint8)
    rows = observations(rows, range(n))
    excluded = {t: cv2.dilate(masks[t].astype(np.uint8), kernel) != 0 for t in {row['frame'] for row in rows}}
    for row in rows:
        groups[row['id']].extend(visible_fragments(row, arrays, excluded))
    boundaries = []
    for name, fragments in groups.items():
        candidates = []
        for sample in fragments:
            witnesses = {}
            for view in fragments:
                frame = view['frame']
                if frame == sample['frame']:
                    continue
                good = heldout_support(sample, view, arrays, tolerance)
                if good.any():
                    witnesses[frame] = witnesses.get(frame, np.zeros_like(good)) | good
            if not witnesses:
                continue
            supported = np.any(list(witnesses.values()), axis=0)
            indices = np.flatnonzero(supported)
            for run in np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1):
                checked = [frame for frame, good in witnesses.items() if good[run].sum() >= 7]
                if len(run) < 7 or not checked:
                    continue
                world = sample['world'][run]
                span = float(np.linalg.norm(np.diff(world, axis=0), axis=1).sum())
                candidates.append((span, len(checked), sample, run, sorted(checked)))
        if candidates:
            _, _, sample, run, checked = max(candidates, key=lambda item: item[:2])
            boundaries.append(dict(id=name, frame=sample['frame'], heldout_frames=checked,
                                   points=sample['world'][run], inward=sample['inward'][run]))
    return boundaries
