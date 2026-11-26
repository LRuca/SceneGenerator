"""Source-bound camera refinement from static image tracks."""
import time

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation, Slerp

from .storage import new_run, read_json, reference, verify, write_json

SCHEMA = 'scene_baseline.camera_calibration.v1'


def background_inliers(source, target):
    """Keep support from either robust estimator if the other is degenerate."""
    good = np.zeros(len(source), dtype=bool)
    estimators = (
        lambda: cv2.findHomography(source, target, cv2.USAC_MAGSAC, 2.),
        lambda: cv2.findFundamentalMat(source, target, cv2.USAC_MAGSAC, 1.4, .999, 3000),
    )
    for fit in estimators:
        try:
            model, inliers = fit()
        except cv2.error:
            # USAC can throw on insufficiently distinct static tracks.
            continue
        if model is not None and inliers is not None:
            good |= inliers.ravel().astype(bool)
    return good


def background_tracks(rgb, excluded):
    n, h, w = excluded.shape
    sift = cv2.SIFT_create(2200)
    matcher = cv2.BFMatcher()
    kernel = np.ones((15, 15), dtype=np.uint8)
    keys, descriptors = [], []
    for image, dynamic in zip(rgb, excluded):
        allowed = (cv2.dilate(dynamic.astype(np.uint8), kernel) == 0).astype(np.uint8)
        gray = cv2.cvtColor((image*255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        points, descriptor = sift.detectAndCompute(gray, allowed)
        keys.append(np.array([point.pt for point in points]).reshape(-1, 2))
        descriptors.append(descriptor)

    offsets = np.cumsum([0, *map(len, keys)])
    links = []
    pairs = []
    for i, desc in enumerate(descriptors):
        if desc is None:
            continue
        for step in (1, 2, 4, 8):
            j = i+step
            if j >= n or descriptors[j] is None:
                continue
            matches = [m[0] for m in matcher.knnMatch(desc, descriptors[j], k=2)
                       if len(m) == 2 and m[0].distance < .73*m[1].distance]
            if len(matches) < 16:
                continue
            src = np.array([m.queryIdx for m in matches])
            dst = np.array([m.trainIdx for m in matches])
            x, y = keys[i][src], keys[j][dst]
            good = background_inliers(x, y)
            if not good.any():
                continue
            links.extend((matches[k].distance, int(offsets[i]+src[k]), int(offsets[j]+dst[k]), i, j)
                         for k in np.flatnonzero(good))
            pairs.append((i, j, src[good], dst[good]))

    parent = list(range(offsets[-1]))
    frames = np.repeat(np.arange(n), np.diff(offsets))
    occupied = {}

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for _, src, dst, i, j in sorted(links):
        a, b = root(src), root(dst)
        if a == b:
            continue
        left = occupied.get(a, {i})
        right = occupied.get(b, {j})
        if left.isdisjoint(right):
            if len(left) < len(right):
                a, b, left, right = b, a, right, left
            parent[b] = a
            occupied[a] = left | right
            occupied.pop(b, None)

    members = {}
    for idx, frame in enumerate(frames):
        group = root(idx)
        if len(occupied.get(group, ())) >= 3:
            members.setdefault(group, []).append((frame, keys[frame][idx-offsets[frame]]))
    # Keep the validation tracks out of camera initialization as well as BA.
    rng = np.random.default_rng(17)
    ordered = sorted(members)
    held = set(rng.choice(ordered, max(1, len(ordered)//5), replace=False)) if ordered else set()
    train, test = [], []
    for group in ordered:
        track = members[group]
        ts = np.array([t for t, _ in track], dtype=int)
        xy = np.array([uv for _, uv in track])
        (test if group in held else train).append((ts, xy))

    homographies = []
    for i, j, first, second in pairs:
        keep = np.array([root(int(offsets[i]+k)) not in held and root(int(offsets[j]+l)) not in held
                         for k, l in zip(first, second)])
        x, y = keys[i][first[keep]], keys[j][second[keep]]
        if len(x) < 16:
            continue
        hom, valid = cv2.findHomography(x, y, cv2.USAC_MAGSAC, 2.)
        if hom is not None and valid.sum() >= 16:
            homographies.append((i, j, hom, x[valid[:, 0] > 0], y[valid[:, 0] > 0]))
    # A fixed budget is enough for a short clip. Favor longer tracks and spread
    # them across time and image cells, so corners in one textured region do not dominate.
    def subsample(tracks, per_cell):
        bins = {}
        result = []
        for ts, xy in sorted(tracks, key=lambda pair: -len(pair[0])):
            x, y = np.floor(xy[len(xy)//2]/[w/6, h/4]).astype(int)
            cell = (int(ts[len(ts)//2])//8, x, y)
            if bins.get(cell, 0) < per_cell:
                result.append((ts, xy))
                bins[cell] = bins.get(cell, 0)+1
        return result
    return subsample(train, 24), subsample(test, 10), homographies


def rotation_candidate(a, links):
    """Estimate shared focal lengths and a global pure-rotation camera timeline."""
    n, h, w = a['depth'].shape
    center = np.median(a['K'][:, :2, 2], axis=0)
    seed = np.median(a['K'][:, [0, 1], [0, 1]], axis=0)
    hom = np.array([row[2] for row in links])
    start = np.array([row[0] for row in links])
    end = np.array([row[1] for row in links])
    if len(hom) < 3 or np.median(np.linalg.norm(hom[:, :2, 2], axis=1)) < 2.:
        return None

    def intrinsics(value):
        fx, fy = np.exp(value)
        return np.array([[fx, 0, center[0]], [0, fy, center[1]], [0, 0, 1.]])

    def angular_error(value):
        K = intrinsics(value)
        singular = np.linalg.svd(np.linalg.inv(K)@hom@K, compute_uv=False)
        return np.log(singular[:, 1:]/singular[:, :1]).ravel()

    focal = least_squares(angular_error, np.log(seed), bounds=(np.log(w/8), np.log(w*10)),
                          loss='soft_l1', f_scale=.008, max_nfev=40)
    K = intrinsics(focal.x)
    canon = np.linalg.inv(K) @ hom @ K
    canon *= np.sign(np.linalg.det(canon))[:, None, None]
    U, _, V = np.linalg.svd(canon)
    relative = U @ V
    original = a['c2w'][:, :3, :3]
    anchor = original[0]
    initial = Rotation.from_matrix(anchor.T@original[1:]).as_rotvec()
    sparsity = lil_matrix((len(links)*3, (n-1)*3), dtype=bool)
    for k, (i, j) in enumerate(zip(start, end)):
        for frame in (i, j):
            if frame:
                sparsity[3*k:3*k+3, 3*(frame-1):3*frame] = True

    def poses(vector):
        return np.concatenate([anchor[None], anchor @ Rotation.from_rotvec(vector.reshape(-1, 3)).as_matrix()])

    def error(vector):
        rot = poses(vector)
        predicted = np.swapaxes(rot[end], 1, 2) @ rot[start]
        return Rotation.from_matrix(predicted @ np.swapaxes(relative, 1, 2)).as_rotvec().ravel()

    fit = least_squares(error, initial.ravel(), jac_sparsity=sparsity.tocsr(),
                        loss='soft_l1', f_scale=.005, max_nfev=40)
    c2w = a['c2w'].copy()
    c2w[:, :3, :3] = poses(fit.x)
    c2w[:, :3, 3] = c2w[0, :3, 3]
    return np.repeat(K[None], n, axis=0), c2w


def normalized_rays(K, pixels):
    rays = (np.linalg.inv(K) @ np.c_[pixels, np.ones(len(pixels))][..., None])[..., 0]
    return rays/np.linalg.norm(rays, axis=1, keepdims=True)


def intersect_rays(origins, rays):
    perpendicular = np.eye(3)-rays[:, :, None]*rays[:, None, :]
    normal = perpendicular.sum(0)
    if np.linalg.cond(normal) > 1e8:
        return None
    return np.linalg.solve(normal, (perpendicular@origins[:, :, None]).sum(0)[:, 0])


def reference_depth(a, frames, pixels):
    uv = np.rint(pixels).astype(int)
    np.clip(uv, [0, 0], np.array(a['depth'].shape[1:][::-1])-1, out=uv)
    return a['depth'][frames, uv[:, 1], uv[:, 0]]


def translation_candidate(a, seed, tracks, *, iterations=55):
    import pycolmap as colmap

    K, rotation = seed
    n, h, w = a['depth'].shape
    # Initialize both the focal shape and the tracked points in the same
    # coordinate system. Keep VGGT's baseline seed for true translation.
    c2w = rotation.copy()
    c2w[:, :3, 3] = a['c2w'][:, :3, 3]
    w2c = np.linalg.inv(c2w)
    camera = colmap.Camera(camera_id=1, model='PINHOLE', width=w, height=h,
                           params=[K[0, 0, 0], K[0, 1, 1], K[0, 0, 2]+.5, K[0, 1, 2]+.5])
    reconstruction = colmap.Reconstruction()
    reconstruction.add_camera(camera)
    rig = colmap.Rig(rig_id=1)
    rig.add_ref_sensor(camera.sensor_id)
    reconstruction.add_rig(rig)
    initialized = []
    pixels = [[] for _ in range(n)]
    for frames, uv in tracks:
        rays = normalized_rays(K[frames], uv)
        depth = reference_depth(a, frames, uv)
        w_rays = (c2w[frames, :3, :3]@rays[..., None])[..., 0]
        origins = c2w[frames, :3, 3]
        lifted = origins+w_rays*(depth/rays[:, 2])[:, None]
        point = np.median(lifted, axis=0)
        indices = []
        for frame, xy in zip(frames, uv):
            indices.append(len(pixels[frame]))
            pixels[frame].append(xy+.5)
        initialized.append((frames, indices, point, depth))

    if len(initialized) < 20 or min(map(len, pixels)) < 8:
        return None

    config = colmap.BundleAdjustmentConfig()
    for t, uv in enumerate(pixels, start=1):
        image = colmap.Image(name=str(t), keypoints=np.asarray(uv), camera_id=1, image_id=t)
        frame = colmap.Frame(frame_id=t, rig_id=1)
        frame.add_data_id(image.data_id)
        reconstruction.add_frame(frame)
        reconstruction.frame(t).set_cam_from_world(1, colmap.Rigid3d(w2c[t-1, :3]))
        image.frame_id = t
        reconstruction.add_image(image)
        reconstruction.register_frame(t)
        config.add_image(t)

    point_ids = []
    for frames, indices, point, _ in initialized:
        track = colmap.Track()
        for frame, index in zip(frames, indices):
            track.add_element(int(frame)+1, index)
        point_ids.append(reconstruction.add_point3D(point, track))

    config.fix_gauge(colmap.BundleAdjustmentGauge.TWO_CAMS_FROM_WORLD)
    options = colmap.BundleAdjustmentOptions()
    options.refine_principal_point = False
    options.refine_extra_params = False
    options.print_summary = False
    options.loss_function_type = colmap.LossFunctionType.CAUCHY
    options.loss_function_scale = 2.
    options.solver_options.max_num_iterations = iterations
    options.solver_options.num_threads = 4
    solver = colmap.create_default_bundle_adjuster(options, config, reconstruction)
    summary = solver.solve()
    if not summary.IsSolutionUsable():
        return None

    for t in range(n):
        w2c[t, :3] = reconstruction.image(t+1).cam_from_world().matrix()
    c2w = np.linalg.inv(w2c)
    K = reconstruction.camera(1).calibration_matrix()
    K[:2, 2] -= .5
    if not (w/8 <= K[0, 0] <= w*10 and w/8 <= K[1, 1] <= w*10):
        return None
    ratios = []
    for point_id, (frames, _, _, original_depth) in zip(point_ids, initialized):
        point = reconstruction.point3D(point_id)
        xyz = point.xyz
        z = np.einsum('ni,ni->n', w2c[frames, 2, :3], xyz-c2w[frames, :3, 3])
        delta = xyz-c2w[frames, :3, 3]
        unit = delta/np.linalg.norm(delta, axis=1, keepdims=True).clip(1e-10)
        angle = np.arccos(np.clip(np.min(unit@unit.T), -1, 1))
        if angle > np.deg2rad(.65) and np.all(z > 0):
            ratios.append(float(np.median(original_depth/z)))
    if len(ratios) < 15:
        return None
    scale = float(np.median(ratios))
    c2w[:, :3, 3] = a['c2w'][0, :3, 3] + (c2w[:, :3, 3]-c2w[0, :3, 3])*scale
    return np.repeat(K[None], n, axis=0), c2w, dict(scale_to_observed_depth=scale, scale_tracks=len(ratios))


def expand_calibration(bundle, frames, candidate):
    """Interpolate camera corrections through frames hidden by foreground."""
    K, refined = candidate
    original = bundle['c2w']
    times = bundle['times_s']
    rotation_delta = refined[:, :3, :3] @ original[frames, :3, :3].transpose(0, 2, 1)
    query = np.clip(times, times[frames[0]], times[frames[-1]])
    corrections = Slerp(times[frames], Rotation.from_matrix(rotation_delta))(query).as_matrix()
    output = original.copy()
    output[:, :3, :3] = corrections @ original[:, :3, :3]
    offsets = refined[:, :3, 3] - original[frames, :3, 3]
    output[:, :3, 3] += np.array([np.interp(times, times[frames], x) for x in offsets.T]).T
    return np.repeat(K[:1], len(times), axis=0), output


def heldout_depth_layers(a, tracks):
    """Partition held-out static tracks by their source depth, before scoring cameras."""
    depth = np.array([np.median(reference_depth(a, frames, uv)) for frames, uv in tracks])
    near_count = len(depth)//5
    if near_count < 12:
        return {}
    order = np.argsort(depth, kind='stable')
    if depth[order[near_count-1]] >= depth[order[len(depth)//2]]:
        return {}
    return dict(near=order[:near_count], remaining=order[near_count:])


def error_quantiles(errors):
    return dict(tracks=len(errors), p50_px=float(np.median(errors)), p90_px=float(np.percentile(errors, 90)))


def evaluate(a, calibration, tracks, *, rotation_only=False, by_frame=False, depth_layers=None):
    """Predict an unused middle observation of each entirely held-out track."""
    K, c2w = calibration
    errors = []
    frame_errors = [[] for _ in c2w]
    for frames, xy in tracks:
        test = len(frames)//2
        keep = np.arange(len(frames)) != test
        cam = c2w[frames]
        rays = normalized_rays(K[frames], xy)
        ray_world = (cam[:, :3, :3]@rays[..., None])[..., 0]
        origin = cam[:, :3, 3]
        direction = np.mean(ray_world[keep], axis=0)
        if not rotation_only:
            point = intersect_rays(origin[keep], ray_world[keep])
            if point is not None and np.all(np.sum((point-origin[keep])*ray_world[keep], axis=1) > 0):
                direction = point-origin[test]
        xyz = cam[test, :3, :3].T@direction
        q = K[frames[test]]@xyz
        error = np.linalg.norm(q[:2]/q[2]-xy[test]) if q[2] > 1e-8 else np.inf
        error = min(float(error), float(max(a['depth'].shape[1:])))
        errors.append(error)
        frame_errors[frames[test]].append(error)
    if by_frame:
        return frame_errors
    if not errors:
        return None
    score = error_quantiles(errors)
    if depth_layers:
        values = np.asarray(errors)
        score['depth_layers'] = {name: error_quantiles(values[index]) for name, index in depth_layers.items()}
    return score


def camera_rejection(current, candidate, relative_gain):
    if candidate['p50_px'] >= current['p50_px']*(1-relative_gain) or candidate['p90_px'] >= current['p90_px']:
        return 'heldout_error_did_not_improve'
    for name, baseline in current.get('depth_layers', {}).items():
        observed = candidate['depth_layers'][name]
        if observed['p90_px'] > baseline['p90_px'] + max(.5, .15*baseline['p90_px']):
            return 'heldout_depth_layer_regressed'
    return None


def guard_local_poses(bundle, candidate, coverage, tracks, *, rotation_only=False):
    """Repair a locally unsupported pose excursion before world geometry is fitted."""
    K, poses = candidate
    raw = bundle['c2w']
    times = bundle['times_s']
    errors = evaluate(bundle, candidate, tracks, rotation_only=rotation_only, by_frame=True)
    angle = lambda p: Rotation.from_matrix(p[:-1, :3, :3].transpose(0, 2, 1) @ p[1:, :3, :3]).magnitude()
    travel = lambda p: np.linalg.norm(np.diff(p[:, :3, 3], axis=0), axis=1)
    radians, distance = angle(poses), travel(poses)
    depth = np.median(bundle['depth'])
    raw_rotation = np.zeros_like(radians) if poses is raw else angle(raw)
    raw_travel = np.zeros_like(distance) if poses is raw else travel(raw)
    bad = ((radians > np.maximum.reduce([3*raw_rotation, np.full(len(radians), np.deg2rad(12)),
                                        np.full(len(radians), 6*np.median(radians))]))
           | (distance > np.maximum.reduce([4*raw_travel, np.full(len(distance), .05*depth),
                                            np.full(len(distance), 8*np.median(distance))])))
    suspicious = np.flatnonzero(bad[:-1] & bad[1:]) + 1
    report = dict(frames=[dict(frame=t, coverage=int(coverage[t]),
                              holdout_tracks=len(values), holdout_median_px=float(np.median(values)) if values else None,
                              step_rotation_deg=float(np.degrees(radians[t-1])) if t else 0.,
                              step_translation=float(distance[t-1]) if t else 0.)
                          for t, values in enumerate(errors)], repairs=[])
    if not len(suspicious):
        return candidate, report
    output = poses.copy()
    for span in np.split(suspicious, np.flatnonzero(np.diff(suspicious) > 1) + 1):
        first, last = span[0]-1, span[-1]+1
        endpoints = [first, last]
        if min(coverage[endpoints]) < 8:
            report['repairs'].append(dict(frames=span.tolist(), selected='uncertain_endpoints'))
            continue
        modes = {}
        for mode in ('absolute', 'aligned_vggt'):
            proposed = output.copy()
            if mode == 'absolute':
                proposed[span, :3, :3] = Slerp(times[endpoints], Rotation.from_matrix(poses[endpoints, :3, :3]))(times[span]).as_matrix()
                for j in range(3):
                    proposed[span, j, 3] = np.interp(times[span], times[endpoints], poses[endpoints, j, 3])
            else:
                anchor_raw = dict(bundle, c2w=raw)
                proposed[span] = expand_calibration(anchor_raw, np.asarray(endpoints), (K[endpoints], poses[endpoints]))[1][span]
                if rotation_only:
                    proposed[span, :3, 3] = poses[first, :3, 3]
            values = evaluate(bundle, (K, proposed), tracks, rotation_only=rotation_only, by_frame=True)
            local = [v for t in span for v in values[t]]
            motion = angle(proposed)[first:last].max() + travel(proposed)[first:last].max()/max(depth, 1e-6)
            modes[mode] = (float(np.median(local)) if local else 0., float(motion), proposed)
        best = min(modes, key=lambda mode: modes[mode][:2])
        old = [v for t in span for v in errors[t]]
        # A true fast pan supported by several independent held-out tracks stays.
        if len(old) >= 4 and np.median(old) <= modes[best][0] + 1.:
            status = 'preserved_by_background'
        else:
            output[span] = modes[best][2][span]
            status = best
        report['repairs'].append(dict(frames=span.tolist(), selected=status))
    return (K, output), report


def long_track_candidate(a, excluded, seed, reference_tracks, reference_score, depth_layers):
    from .camera_flow import exclude_shared_features, flow_tracks, rotation_residual_layers

    raw, held = flow_tracks(a['rgb'], excluded)
    train = exclude_shared_features(raw, reference_tracks)
    report = dict(training_tracks=len(train), held_out_tracks=len(held),
                  removed_descriptor_holdout_overlap=len(raw)-len(train))
    if len(train) < 60 or len(held) < 60:
        return None, dict(report, reason='insufficient_long_background_tracks')
    deviations, large = rotation_residual_layers(seed, held)
    report['high_parallax_tracks'] = len(large)
    report['high_parallax_median_px'] = float(np.median(deviations[large]))
    if report['high_parallax_median_px'] < max(3., .006 * min(excluded.shape[1:])):
        return None, dict(report, reason='insufficient_residual_motion')
    flow_layers = heldout_depth_layers(a, held)
    flow_layers['high_parallax'] = large
    coverage = np.bincount(np.concatenate([t for t, _ in train]), minlength=len(excluded))
    frames = np.flatnonzero(coverage >= 8)
    if len(frames) < .8 * len(excluded):
        return None, dict(report, reason='insufficient_long_track_frame_coverage')
    partial = {key: a[key][frames] for key in ('K', 'c2w', 'depth', 'times_s')}
    reindex = np.full(len(excluded), -1)
    reindex[frames] = np.arange(len(frames))
    reduced = [(reindex[t[coverage[t] >= 8]], uv[coverage[t] >= 8]) for t, uv in train
               if (coverage[t] >= 8).sum() >= 6]
    fit = translation_candidate(partial, tuple(value[frames] for value in seed), reduced, iterations=40)
    if fit is None:
        return None, dict(report, reason='no_scale_verified_long_track_translation')
    refined = expand_calibration(a, frames, fit[:2])
    refined, local = guard_local_poses(a, refined, coverage, held)
    original = evaluate(a, seed, held, rotation_only=True, depth_layers=flow_layers)
    proposed = evaluate(a, refined, held, depth_layers=flow_layers)
    reference = evaluate(a, refined, reference_tracks, depth_layers=depth_layers)
    report.update(rotation=original, translation=proposed, descriptor_holdout=reference,
                  local_validation=local, **fit[2])
    if camera_rejection(original, proposed, .1):
        return None, dict(report, reason='long_track_holdout_did_not_improve')
    for name in ('near', 'high_parallax'):
        if name in flow_layers and proposed['depth_layers'][name]['p90_px'] >= original['depth_layers'][name]['p90_px'] * .9:
            return None, dict(report, reason='near_or_high_parallax_tail_did_not_improve')
    for before, after in [(reference_score, reference), *[
            (reference_score['depth_layers'][key], reference['depth_layers'][key]) for key in depth_layers]]:
        if any(after[q] > before[q] + max(.5, .15 * before[q]) for q in ('p50_px', 'p90_px')):
            return None, dict(report, reason='descriptor_holdout_regressed')
    return refined, report



def calibrate(a, excluded):
    started = time.monotonic()
    n = len(a['depth'])
    if n < 4:
        return None, dict(selected='vggt', reason='too_few_frames')
    tracks, test, homographies = background_tracks(a['rgb'], excluded)
    coverage = np.bincount(np.concatenate([t for t, _ in tracks]), minlength=n) if tracks else np.zeros(n)
    diagnostics = dict(training_tracks=len(tracks), validation_tracks=len(test), homographies=len(homographies),
                       minimum_tracks_per_frame=int(coverage.min()), selected='vggt')
    frames = np.flatnonzero(coverage >= 8)
    if len(frames) < max(4, n*.65) or len(test) < 25:
        return None, dict(diagnostics, reason='insufficient_static_tracks', seconds=time.monotonic()-started)
    # Estimate camera parameters only where the static background is observed.
    frame_map = dict(zip(frames, range(len(frames))))
    partial = {k: a[k][frames] for k in ('K', 'c2w', 'depth', 'times_s')}
    filtered = []
    for ts, xy in tracks:
        keep = np.isin(ts, frames)
        if keep.sum() >= 3:
            filtered.append((np.array([frame_map[t] for t in ts[keep]]), xy[keep]))
    pairs = [(frame_map[i], frame_map[j], H, x, y)
             for i, j, H, x, y in homographies if i in frame_map and j in frame_map]
    roi = rotation_candidate(partial, pairs)
    diagnostics['interpolated_frames'] = np.flatnonzero(coverage < 8).tolist()
    original = (a['K'], a['c2w'])
    original, vggt_local = guard_local_poses(a, original, coverage, test)
    diagnostics['local_validation'] = dict(vggt=vggt_local)
    depth_layers = heldout_depth_layers(a, test)
    baseline = evaluate(a, original, test, depth_layers=depth_layers)
    scores = dict(vggt=baseline)
    current = baseline
    selection = original if any(row['selected'] in ('absolute', 'aligned_vggt')
                                for row in vggt_local['repairs']) else None
    rejected = {}
    if roi is not None:
        pan = expand_calibration(a, frames, roi)
        pan[1][:, :3, 3] = roi[1][0, :3, 3]
        pan, rotation_local = guard_local_poses(a, pan, coverage, test, rotation_only=True)
        diagnostics['local_validation']['rotation'] = rotation_local
        rotation = evaluate(a, pan, test, rotation_only=True, depth_layers=depth_layers)
        scores['rotation'] = rotation
        reason = camera_rejection(current, rotation, .10)
        if reason:
            rejected['rotation'] = reason
        else:
            selection, current = pan, rotation
            diagnostics['selected'] = 'rotation'
    else:
        rejected['rotation'] = 'insufficient_rotation_evidence'

    # The translation solver can initialize from source geometry when the
    # homographies do not establish a rotation-only camera.
    seed = roi if roi is not None else (partial['K'], partial['c2w'])
    try:
        full = translation_candidate(partial, seed, filtered)
    except ImportError:
        diagnostics['translation_backend'] = 'pycolmap_unavailable'
        full = None
    if full is not None:
        shifted = expand_calibration(a, frames, full[:2])
        shifted, translation_local = guard_local_poses(a, shifted, coverage, test)
        diagnostics['local_validation']['translation'] = translation_local
        full_score = evaluate(a, shifted, test, depth_layers=depth_layers)
        scores['translation'] = full_score
        reason = camera_rejection(current, full_score, .15)
        if reason:
            rejected['translation'] = reason
        else:
            selection = shifted
            diagnostics.update(selected='translation', **full[2])
    elif 'translation_backend' not in diagnostics:
        rejected['translation'] = 'no_scale_verified_translation'
    if diagnostics['selected'] == 'rotation' and 'translation_backend' not in diagnostics:
        long_pose, long_report = long_track_candidate(a, excluded, selection, test, current, depth_layers)
        diagnostics['long_tracks'] = long_report
        if long_pose is not None:
            selection = long_pose
            scores['translation_long_tracks'] = long_report['descriptor_holdout']
            diagnostics['selected'] = 'translation_long_tracks'
        else:
            rejected['translation_long_tracks'] = long_report['reason']
    diagnostics['rejected_candidates'] = rejected
    return selection, dict(diagnostics, validation=scores, seconds=time.monotonic()-started)


def publish(a, excluded, geometry, observations, out):
    output = new_run(out)
    selected, report = calibrate(a, excluded)
    write_json(output/'report.json', dict(report, geometry=geometry, observations=observations))
    if selected is None:
        return None
    K, c2w = selected
    write_json(output/'camera.json', dict(schema=SCHEMA, mode=report['selected'],
               geometry=geometry, observations=observations, K=K.tolist(), c2w=c2w.tolist(),
               report=reference(output/'report.json')))
    return reference(output/'camera.json')


def apply_calibration(a, geometry, binding):
    model = read_json(verify(binding))
    if model.get('schema') != SCHEMA or model.get('geometry') != geometry:
        raise ValueError('Camera calibration belongs to a different geometry source')
    from .structure_refinement import camera_arrays
    return camera_arrays(a, dict(model, schema='scene_baseline.camera_model.v1'))


def calibrate_plan(plan, out):
    """Use the reviewed moving identities in the existing initialization plan."""
    from .contracts import load_bundle

    geometry = plan['geometry']
    _, observations = load_bundle(verify(geometry))
    excluded = np.zeros_like(observations['depth'], dtype=bool)
    bindings = {}
    for entity in plan['entities']:
        if entity['motion'] == 'static':
            continue
        for field in ('observation', 'head_observation', 'base_observation', 'lid_observation'):
            if field not in entity:
                continue
            binding = entity[field]
            key = (binding['data']['path'], binding['candidate'])
            if key in bindings:
                continue
            manifest = read_json(verify(binding['manifest']))
            if manifest['geometry_manifest'] != geometry or manifest['data'] != binding['data']:
                raise ValueError('Camera exclusion mask belongs to a different geometry source')
            with np.load(verify(binding['data']), allow_pickle=False) as data:
                mask = data['masks'][data['ids'].tolist().index(binding['candidate'])]
                if mask.shape != excluded.shape:
                    raise ValueError('Camera exclusion mask does not match source dimensions')
                excluded |= mask
            bindings[key] = binding
    return publish(observations, excluded, geometry, list(bindings.values()), out)
