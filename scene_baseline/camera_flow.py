"""Supplement descriptor matches with longer source-visible background tracks."""

import cv2
import numpy as np


def flow_tracks(rgb, excluded):
    """Track opening-frame corners in both directions across each adjacent pair."""
    n, h, w = excluded.shape
    if n < 8:
        return [], []
    gray = [cv2.cvtColor((np.clip(image, 0., 1.) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
            for image in rgb]
    kernel = np.ones((7, 7), dtype=np.uint8)
    blocked = np.stack([cv2.dilate(frame.astype(np.uint8), kernel).astype(bool) for frame in excluded])
    corners = cv2.goodFeaturesToTrack(gray[0], 2000, .004, 6, mask=(~blocked[0]).astype(np.uint8))
    if corners is None:
        return [], []
    tracks = np.full((len(corners), n, 2), np.nan, dtype=np.float32)
    tracks[:, 0] = corners[:, 0]
    active = np.arange(len(corners))
    options = dict(winSize=(21, 21), maxLevel=3)
    for t in range(1, n):
        if not len(active):
            break
        points = tracks[active, t - 1, None]
        next_points, status, _ = cv2.calcOpticalFlowPyrLK(gray[t - 1], gray[t], points, None, **options)
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(gray[t], gray[t - 1], next_points, None, **options)
        pixels = next_points[:, 0]
        finite = np.isfinite(pixels).all(axis=1)
        coords = np.rint(np.where(finite[:, None], pixels, -1)).astype(int)
        inside = ((coords >= 0) & (coords < [w, h])).all(axis=1)
        x, y = np.clip(coords, [0, 0], [w - 1, h - 1]).T
        good = (status[:, 0].astype(bool) & reverse[:, 0].astype(bool) & finite & inside & ~blocked[t, y, x]
                & (np.linalg.norm(back[:, 0] - points[:, 0], axis=1) < .8))
        active = active[good]
        tracks[active, t] = pixels[good]

    # Split physical features before fitting. Short fragments cannot establish
    # the broad baseline that this candidate is meant to supplement.
    order = np.random.default_rng(13).permutation(len(tracks))
    valid = np.isfinite(tracks[..., 0])
    minimum = max(6, round(.2 * n))

    def selected(indices):
        return [(np.flatnonzero(valid[i]), tracks[i, valid[i]].astype(float))
                for i in indices if valid[i].sum() >= minimum]

    return selected(order[::2]), selected(order[1::2])


def exclude_shared_features(train, held, radius=3.):
    "A track seen in descriptor holdout cannot also train the flow candidate."
    from collections import defaultdict
    from scipy.spatial import cKDTree

    points = defaultdict(list)
    for frames, pixels in held:
        for t, point in zip(frames, pixels):
            points[t].append(point)
    trees = {t: cKDTree(value) for t, value in points.items()}
    return [(frames, pixels) for frames, pixels in train
            if sum(t in trees and trees[t].query(point)[0] <= radius
                   for t, point in zip(frames, pixels)) < 2]



def rotation_residual_layers(seed, tracks):
    """Identify features with the largest measured motion after derotation."""
    K, c2w = seed
    anchor = c2w[0, :3, :3].T
    values = []
    for frames, pixels in tracks:
        rays = np.linalg.solve(K[frames], np.c_[pixels, np.ones(len(pixels))][..., None])
        directions = (anchor @ c2w[frames, :3, :3] @ rays)[..., 0]
        projected = directions @ K[0].T
        if np.any(projected[:, 2] <= 0):
            values.append(0.)
            continue
        normalized = projected[:, :2] / projected[:, 2:]
        values.append(np.percentile(np.linalg.norm(normalized - np.median(normalized, axis=0), axis=1), 90))
    count = max(12, len(values) // 10)
    return np.asarray(values), np.argsort(values, kind='stable')[-count:]
