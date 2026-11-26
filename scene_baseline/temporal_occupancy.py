"""Agent image hypotheses -> bidirectional observations -> coarse whole occupancy.

Coordinates are normalized image edges (pixel center u maps to (u+.5)/W).
Offscreen hypotheses are allowed. They are priors, never segmentation truth.
Tracking thresholds only select measurements; they never reject a scene.
"""
import itertools
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

SCHEMA = 'scene_baseline.spatial_hypotheses.v1'
LANDMARKS = ['head', 'waist', 'knee', 'ankle']


def validate(document, geometry, shape, entity_ids):
    n, h, w = shape
    if document.get('schema') != SCHEMA or document.get('geometry') != geometry:
        raise ValueError('Spatial hypotheses must bind the current geometry')
    if document.get('coordinate_space') != 'normalized_image_edges' or document.get('image_hw') != [h, w]:
        raise ValueError('Spatial hypothesis coordinate contract')
    if not document.get('reviewer') or not document.get('analysis'):
        raise ValueError('Spatial hypotheses require an agent and evidence analysis')
    entities = document.get('entities', [])
    ids = [e['id'] for e in entities]
    if not ids or len(set(ids)) != len(ids) or not set(ids) <= set(entity_ids):
        raise ValueError('Spatial hypothesis entity identity')
    for entity in entities:
        if entity.get('kind') not in ('box', 'two_hinge_human'):
            raise ValueError('Unsupported coarse spatial hypothesis')
        keys = entity.get('keyframes', [])
        frames = [k['frame'] for k in keys]
        if not frames or frames != sorted(set(frames)) or any(type(t) is not int or not 0 <= t < n for t in frames):
            raise ValueError('Spatial keyframe indices')
        intervals = entity.get('unseen_intervals', [])
        for interval in intervals:
            start, end = interval['frames']
            if (type(start) is not int or type(end) is not int or not 0 <= start <= end < n
                or interval.get('basis') not in ('occluded', 'offscreen', 'unresolved_path')
                or not interval.get('evidence')):
                raise ValueError('Unseen intervals need source-frame bounds and evidence of invisibility')
            for name, boundary in (('disappearance', start), ('reappearance', end)):
                event = interval.get(name)
                if event is not None:
                    from .visibility_transition import validate_event
                    validate_event(event, name, boundary, n, entity['id'])
        if intervals:
            shown = spatial_visibility(entity, n)
            if not shown.any() or not shown[frames].all():
                raise ValueError('Spatial keyframes must be outside declared unseen intervals')
            if any(not any(span.start <= t < span.stop for t in frames) for span in visible_spans(shown)):
                raise ValueError('Each visible span needs its own source-frame spatial key')
            for interval in intervals:
                for name in ('disappearance', 'reappearance'):
                    if name in interval and any(
                            shown[sample['frame']] != (sample['visible_box'] is not None)
                            for sample in interval[name]['samples']):
                        raise ValueError('Transition samples must agree with the declared unseen spans')
        if 'facing' in entity:
            facing = entity['facing']
            directions = facing.get('keys', [])
            direction_frames = [k['frame'] for k in directions]
            if (entity['kind'] != 'two_hinge_human' or not facing.get('evidence')
                or direction_frames != sorted(set(direction_frames))
                or any(type(t) is not int or not 0 <= t < n for t in direction_frames)
                or any(not np.isfinite(k['offset_deg']) or abs(k['offset_deg']) > 180 for k in directions)):
                raise ValueError('Facing needs evidence and ordered camera-relative direction keys')
            if not set(facing.get('review_with', [])) <= set(entity_ids) - {entity['id']}:
                raise ValueError('Facing review context must reference another scene entity')
        if 'axis_bend' in entity:
            from .arc_box import validate_hypothesis
            if entity['kind'] != 'box' or 'rigid_pose' in entity:
                raise ValueError('Axis bend and rigid pose are alternative box fits')
            validate_hypothesis(entity['axis_bend'], spatial_visibility(entity, n))
        if 'rigid_pose' in entity:
            from .rigid_pose import validate_pose
            if entity['kind'] != 'box':
                raise ValueError('Rigid pose requires box occupancy')
            validate_pose(entity['rigid_pose'], spatial_visibility(entity, n))
        if entity.get('facing_tracks'):
            from .rigid_facing import validate_facing_tracks
            if entity.get('rigid_pose', {}).get('front_axis') is None:
                raise ValueError('Image-facing evidence requires a signed rigid front')
            validate_facing_tracks(entity['facing_tracks'], n, spatial_visibility(entity, n))
        if entity.get('image_tracks'):
            from .image_track import validate_tracks
            validate_tracks(entity['image_tracks'], n, spatial_visibility(entity, n))
        if entity.get('continuous_crop_spans'):
            from .continuous_crop import validate_crop
            shown = spatial_visibility(entity, n)
            for span in entity['continuous_crop_spans']:
                validate_crop(span, n, shown)
        if entity.get('crop_spans'):
            from .visibility_transition import validate_crop_span
            parts = {part['id'] for part in entity.get('rigid_pose', {}).get('parts', [])}
            shown = spatial_visibility(entity, n)
            for crop in entity['crop_spans']:
                validate_crop_span(crop, parts, shown)
        for key in keys:
            if not key.get('evidence'):
                raise ValueError('Spatial keyframes need source-frame evidence')
            if entity['kind'] == 'box':
                box = np.asarray(key['box'], float)
                if box.shape != (4,) or not np.isfinite(box).all() or np.any(box[2:] <= box[:2]):
                    raise ValueError('Invalid complete occupancy box')
                point = np.asarray(key['anchor'], float)
                if point.shape != (2,) or not np.isfinite(point).all():
                    raise ValueError('Invalid visible anchor')
            else:
                points = np.asarray([key['landmarks'][name] for name in LANDMARKS], float)
                angles = np.asarray(key['angles'], float)
                if points.shape != (4, 2) or angles.shape != (2,) or not np.isfinite(points).all() or not np.isfinite(angles).all():
                    raise ValueError('Invalid coarse body hypothesis')
                if not set(key.get('inferred', [])) <= set(LANDMARKS):
                    raise ValueError('Unknown inferred body landmark')
                if not set(key.get('unobserved', [])) <= set(key.get('inferred', [])):
                    raise ValueError('Occluded body points must be among inferred landmarks')
                if 'amodal_box' in key:
                    box = np.asarray(key['amodal_box'], float)
                    if box.shape != (4,) or not np.isfinite(box).all() or np.any(box[2:] <= box[:2]):
                        raise ValueError('Amodal human prior needs a finite ordered box')
    return {e['id']: e for e in entities}


def spatial_visibility(spec, n):
    shown = np.ones(n, dtype=bool)
    for interval in spec.get('unseen_intervals', []):
        start, end = interval['frames']
        shown[start:end+1] = False
    return shown


def visible_spans(shown):
    edges = np.flatnonzero(np.diff(np.r_[False, shown, False]))
    return [slice(start, stop) for start, stop in edges.reshape(-1, 2)]


def interpolate(frames, values, n):
    values = np.asarray(values, float)
    flat = values.reshape(len(frames), -1)
    return np.stack([np.interp(np.arange(n), frames, column) for column in flat.T], -1).reshape((n,) + values.shape[1:])


def joint_smooth(guide, observations):
    """One offline solve: a later observation also changes preceding frames."""
    guide = np.asarray(guide, float)
    n = len(guide)
    lhs = np.eye(n) * .08
    rhs = guide.reshape(n, -1) * .08
    for t, value, weight in observations:
        lhs[t, t] += weight
        rhs[t] += np.asarray(value).ravel() * weight
    if n > 2:
        second = np.diff(np.eye(n), n=2, axis=0)
        lhs += .6 * second.T @ second
    return np.linalg.solve(lhs, rhs).reshape(guide.shape)


def track_patch(gray, masks, frame, point):
    """Sparse LK patch translation in both directions, checked by reverse flow.

    A joint/box anchor can be interior texture rather than a detected corner.
    Track nearby visible pixels and apply their robust displacement to it.
    No invisible point is declared measured, and no failed track is extrapolated.
    """
    import cv2
    n, h, w = masks.shape
    point = np.asarray(point, float)
    if not (0 <= point[0] < w and 0 <= point[1] < h):
        return []
    radius = max(5, round(min(h, w) * .035))
    yy, xx = np.mgrid[:h, :w]
    region = masks[frame] & ((xx-point[0])**2 + (yy-point[1])**2 < radius**2)
    seeds = cv2.goodFeaturesToTrack(gray[frame], maxCorners=16, qualityLevel=.015,
                                   minDistance=3, mask=region.astype('uint8')*255)
    if seeds is None:
        return []
    observations = []
    for direction in (-1, 1):
        previous = frame
        points = seeds.copy()
        center = point.copy()
        for t in range(frame+direction, n if direction == 1 else -1, direction):
            current, ok, _ = cv2.calcOpticalFlowPyrLK(gray[previous], gray[t], points, None,
                winSize=(25, 25), maxLevel=3)
            if current is None:
                break
            reverse, back_ok, _ = cv2.calcOpticalFlowPyrLK(gray[t], gray[previous], current, None,
                winSize=(25, 25), maxLevel=3)
            if reverse is None:
                break
            xy = current[:, 0]
            inside = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
            ix = np.clip(np.rint(xy[:, 0]).astype(int), 0, w-1)
            iy = np.clip(np.rint(xy[:, 1]).astype(int), 0, h-1)
            valid = ok.ravel().astype(bool) & back_ok.ravel().astype(bool) & inside
            valid &= np.linalg.norm(reverse[:, 0]-points[:, 0], axis=1) < 1.5
            valid &= masks[t, iy, ix]
            if not valid.any():
                break
            shift = np.median(xy[valid]-points[valid, 0], axis=0)
            center += shift
            weight = min(1., valid.sum()/4) / (1+abs(t-frame)/12)
            observations.append((t, center.copy(), weight))
            points = current[valid].copy()
            previous = t
    return observations


def propagate(spec, a, mask):
    if spec.get('unseen_intervals'):
        n = len(mask)
        shown = spatial_visibility(spec, n)
        fields = ('boxes_uv', 'anchor_uv') if spec['kind'] == 'box' else ('landmarks_uv', 'landmark_weights')
        timeline = {}
        counts = {}
        for span in visible_spans(shown):
            keys = [dict(key, frame=key['frame']-span.start) for key in spec['keyframes']
                    if span.start <= key['frame'] < span.stop]
            _, segment = propagate(dict(kind=spec['kind'], keyframes=keys), {'rgb': a['rgb'][span]}, mask[span])
            for field in fields:
                values = np.asarray(segment[field])
                if field not in timeline:
                    timeline[field] = np.repeat(values[:1], n, axis=0)
                timeline[field][span] = values
            for name, count in segment['track_observations'].items():
                counts[name] = counts.get(name, 0) + count
        # The scene contract requires finite timeline arrays. These copies are
        # serialization placeholders and carry no observation or rendered state.
        for values in timeline.values():
            known = np.flatnonzero(shown)
            previous = np.searchsorted(known, np.flatnonzero(~shown), side='right')-1
            values[~shown] = values[known[np.maximum(0, previous)]]
        if 'landmark_weights' in timeline:
            timeline['landmark_weights'][~shown] = 0.
        return timeline[fields[0]], dict(
            **{name: values.tolist() for name, values in timeline.items()},
            keyframes=[key['frame'] for key in spec['keyframes']], track_observations=counts,
            method='independent bidirectional fits within source-visible spans',
            unseen_intervals=spec['unseen_intervals'],
            hidden_policy='unseen spans retain identity; numeric placeholders are excluded from fitting evidence and rendering')
    import cv2
    n, h, w = mask.shape
    rgb = np.asarray(a['rgb'])
    gray = [cv2.cvtColor(np.clip(im*255, 0, 255).astype('uint8'), cv2.COLOR_RGB2GRAY) for im in rgb]
    keys = spec['keyframes']
    frames = [k['frame'] for k in keys]
    names = ['anchor'] if spec['kind'] == 'box' else LANDMARKS
    tracks, counts, confidence = [], {}, []
    for name in names:
        values = [(np.asarray(k['anchor'] if name == 'anchor' else k['landmarks'][name])*[w, h]-.5) for k in keys]
        guide = interpolate(frames, values, n)
        observations = []
        weights = np.full(n, .1)
        unavailable = {key['frame'] for key in keys if name in key.get('unobserved', ())}
        if unavailable:
            available = [(t, point) for t, point in zip(frames, values) if t not in unavailable]
            if available:
                usable_frames, usable_values = zip(*available)
                guide = interpolate(usable_frames, usable_values, n)
            for t in unavailable:
                weights[t] = 0.
        for key, point in zip(keys, values):
            if key['frame'] in unavailable:
                continue
            inferred = name in key.get('inferred', [])
            observations.append((key['frame'], point, 2. if inferred else 20.))
            if not inferred:
                weights[key['frame']] = 1.
                tracked = track_patch(gray, mask, key['frame'], point)
                for t, _, weight in tracked:
                    weights[t] = max(weights[t], weight)
                observations += tracked
        tracks.append(joint_smooth(guide, observations))
        confidence.append(weights)
        counts[name] = len(observations)-len(keys)+len(unavailable)
    points = np.stack(tracks, 1)
    report = dict(keyframes=frames, track_observations=counts,
        method='bidirectional mask-supported LK patches and one offline weighted trajectory solve',
        hidden_policy='failed/offscreen tracks are not observations; agent hypotheses and temporal interpolation remain priors')
    if spec['kind'] == 'box':
        # A later complete extent supplies the offset from a tracked fragment.
        # Neither mask center nor visible area enters the complete-box dimensions.
        boxes = np.array([k['box'] for k in keys])*[w, h, w, h]-.5
        anchors = np.asarray(values)
        offsets = (boxes[:, :2]+boxes[:, 2:])/2-anchors
        sizes = boxes[:, 2:]-boxes[:, :2]
        centers = points[:, 0]+interpolate(frames, offsets, n)
        extents = interpolate(frames, sizes, n)
        boxes = np.concatenate([centers-extents/2, centers+extents/2], -1)
        report.update(boxes_uv=boxes.tolist(), anchor_uv=points[:, 0].tolist(),
            whole_center_policy='tracked visible anchor plus agent complete-occupancy offset; future keys constrain earlier frames')
        return boxes, report
    report['landmarks_uv'] = points.tolist()
    report['landmark_weights'] = np.stack(confidence, axis=1).tolist()
    return points, report


def visible_depth(a, mask):
    values, frames = [], []
    for t, q in enumerate(mask):
        z = a['depth'][t][q]
        z = z[np.isfinite(z) & (z > 0)]
        if len(z):
            values.append(np.median(z));frames.append(t)
    if not frames:
        raise ValueError('No depth observations to lift coarse occupancy')
    return np.interp(np.arange(len(mask)), frames, values)


def unproject(uv, depth, a):
    rays = np.einsum('nij,nj->ni', np.linalg.inv(a['K']), np.c_[uv, np.ones(len(uv))])
    return np.einsum('nij,nj->ni', a['c2w'][:, :3, :3], rays*depth[:, None])+a['c2w'][:, :3, 3]


def project(world, a):
    camera = np.linalg.inv(a['c2w'])
    xyz = np.einsum('nij,npj->npi', camera[:, :3, :3], world)+camera[:, None, :3, 3]
    pixels = np.einsum('nij,npj->npi', a['K'], xyz)
    return pixels[..., :2]/np.maximum(xyz[..., 2:], 1e-6)


def _sparsity(n, shared, local, per_frame, extra_shared=0):
    """Residual layout: per-frame observations, shared prior, temporal second diff."""
    rows = n*per_frame+extra_shared+max(0, n-2)*local
    pattern = lil_matrix((rows, shared+n*local), dtype=int)
    for t in range(n):
        pattern[t*per_frame:(t+1)*per_frame, :shared] = 1
        pattern[t*per_frame:(t+1)*per_frame, shared+t*local:shared+(t+1)*local] = 1
    pattern[n*per_frame:n*per_frame+extra_shared, :shared] = 1
    start = n*per_frame+extra_shared
    for t in range(n-2):
        pattern[start+t*local:start+(t+1)*local, shared+t*local:shared+(t+3)*local] = 1
    return pattern.tocsr()


def lift_box(boxes, a, mask, rotation, shown=None):
    n, h, w = mask.shape
    shown = np.ones(n, dtype=bool) if shown is None else shown
    smooth = shown[:-2] & shown[1:-1] & shown[2:]
    surface = visible_depth(a, mask)
    # A box side whose visible mask reaches the image border is open: the whole object
    # continues past the frame, so its projection must reach the border and may pass it.
    open_sides = np.zeros((n, 4), dtype=bool)
    for t in np.flatnonzero(shown):
        y, x = np.nonzero(mask[t])
        if len(x):
            open_sides[t] = [x.min() <= 1, y.min() <= 1, x.max() >= w-2, y.max() >= h-2]
    border = np.array([0., 0., w - 1., h - 1.])
    # Tracked boxes can drift inward even on frames where the source mask reaches
    # the border. Use the camera raster boundary for the open side on those frames.
    boxes = np.where(open_sides, border, boxes)
    widths = ((boxes[:, 2]-boxes[:, 0])*surface/a['K'][:, 0, 0])[shown]
    heights = ((boxes[:, 3]-boxes[:, 1])*surface/a['K'][:, 1, 1])[shown]
    whole = ~open_sides[shown].any(1)
    # Cut-off views understate the size: use whole views when any, else the largest cut view.
    width = np.median(widths[whole]) if whole.any() else widths.max()
    height = np.median(heights[whole]) if whole.any() else heights.max()
    thickness = min(width, height)*.45  # explicitly unobserved transverse prior
    depth = surface+thickness/2
    centers0 = unproject((boxes[:, :2]+boxes[:, 2:])/2, depth, a)
    scale = np.median(surface)
    corners = np.array(list(itertools.product([-.5, .5], repeat=3)))
    def residual(value):
        size = np.r_[np.exp(value[:2]), thickness]
        centers = value[2:].reshape(n, 3)
        uv = project((corners*size)@rotation.T+centers[:, None], a)
        predicted = np.concatenate([uv.min(1), uv.max(1)], -1)
        # Depth is a weak lifting prior; image occupancy is the task constraint.
        signed = predicted-boxes
        one_sided = np.concatenate([np.maximum(signed[:, :2], 0), np.minimum(signed[:, 2:], 0)], -1)
        error = np.c_[np.where(open_sides, 8 * one_sided, signed)/max(h, w), (centers-centers0)/scale*.1]
        return np.r_[(error*shown[:, None]).ravel(), (np.diff(centers, n=2, axis=0)*smooth[:, None]).ravel()/scale*.5]
    fit = least_squares(residual, np.r_[np.log([width, height]), centers0.ravel()],
        jac_sparsity=_sparsity(n, 2, 3, 7), max_nfev=60, loss='soft_l1', f_scale=.03)
    centers = fit.x[2:].reshape(n, 3)
    size = np.r_[np.exp(fit.x[:2]), thickness]
    return centers, size, dict(lift='joint projected whole-box fit, shared physical dimensions, weak observed depth prior',
        transverse_extent='unobserved 0.45 * min(width,height) prior', evaluations=fit.nfev,
        border_open_frames=int(open_sides.any(1).sum()),
        reprojection_rms=float(np.sqrt(np.mean(residual(fit.x)[:n*7].reshape(n, 7)[shown, :4]**2))))


def body_landmarks(height, angles):
    knee = np.tile([0., .28, 0.], (len(angles), 1))*height
    def direction(theta):
        return np.c_[-np.sin(theta), np.cos(theta), np.zeros(len(theta))]
    waist = knee+direction(angles[:, 0])*(.25*height)
    head = waist+direction(angles.sum(1))*(.39*height)
    ankle = np.tile([0., .02, 0.], (len(angles), 1))*height
    return np.stack([head, waist, knee, ankle], 1)


def facing_rotation(facing, points, a, depth, up, fallback_frame):
    """Resolve reference-frame directions once, then interpolate world yaw."""
    n = len(points)
    reference_keys = facing.get('keys') or [dict(frame=fallback_frame, offset_deg=0.)]
    heads = unproject(points[:, 0], depth, a)
    reference = a['c2w'][0, :3, 0].copy()
    reference -= up * (reference @ up)
    reference /= np.linalg.norm(reference)
    transverse = np.cross(up, reference)
    headings = []
    for key in reference_keys:
        t = key['frame']
        toward = a['c2w'][t, :3, 3] - heads[t]
        toward -= up * (toward @ up)
        if np.linalg.norm(toward) < 1e-8:
            toward = np.cross(a['c2w'][t, :3, 0], up)
        toward /= np.linalg.norm(toward)
        offset = np.deg2rad(key['offset_deg'])
        front = np.cos(offset) * toward + np.sin(offset) * np.cross(up, toward)
        headings.append(np.arctan2(front @ transverse, front @ reference))
    yaw = np.interp(np.arange(n), [k['frame'] for k in reference_keys], np.unwrap(headings))
    front = np.cos(yaw[:, None]) * reference + np.sin(yaw[:, None]) * transverse
    # Local +X points from hips to knees for a positive seated knee angle.
    return np.stack([front, np.broadcast_to(up, front.shape), np.cross(front, up)], axis=-1)


def lift_human(points, spec, a, mask, rotation, landmark_weights=None, depth=None):
    n, h, w = mask.shape
    shown = spatial_visibility(spec, n)
    smooth = shown[:-2] & shown[1:-1] & shown[2:]
    depth = visible_depth(a, mask) if depth is None else depth
    shin = np.linalg.norm(points[:, 2]-points[:, 3], axis=1)
    sizes = shin*depth/a['K'][:, 1, 1]/.26
    keys = spec['keyframes']
    prior = np.full(n, np.nan)
    for key in keys:
        if 'amodal_box' in key:
            t = key['frame']
            prior[t] = key['amodal_box'][3]*h-.5
    has_prior = np.isfinite(prior)
    if has_prior.any():
        t = np.flatnonzero(has_prior)
        extent = np.maximum(prior[t] - points[t, 0, 1], 1.)
        sizes = extent*depth[t]/a['K'][t, 1, 1]/.90
    elif any(key.get('unobserved') for key in keys):
        available = np.zeros((n, 4), dtype=bool)
        for key in keys:
            hidden = set(key.get('unobserved', ()))
            available[key['frame']] = [name not in hidden for name in LANDMARKS]
        complete = shown & available[:, 2] & available[:, 3]
        upper = shown & available[:, 0] & available[:, 1]
        if complete.any():
            sizes = sizes[complete]
        elif upper.any():
            # Body model's head/waist segment, independent of truncated legs.
            torso = np.linalg.norm(points[:, 0]-points[:, 1], axis=1)
            sizes = (torso*depth/a['K'][:, 1, 1]/.38)[upper]
        else:
            # Broad head-width prior using the upper part of the visible mask.
            widths = []
            for t in np.flatnonzero(shown):
                yy, xx = np.nonzero(mask[t])
                if len(yy):
                    head = xx[yy <= yy.min() + max(1, .15*np.ptp(yy))]
                    widths.append((np.ptp(head)+1)*depth[t]/a['K'][t,0,0]/.16)
            sizes = widths or sizes[shown]
    else:
        sizes = sizes[shown]
    height0 = max(float(np.median(sizes)), 1e-6)
    frames = [k['frame'] for k in keys]
    angles0 = interpolate(frames, [k['angles'] for k in keys], n)
    scale = np.median(depth)
    rotations = np.broadcast_to(rotation, (n, 3, 3))
    weights = np.ones((n, 4, 1)) if landmark_weights is None else np.sqrt(np.asarray(landmark_weights)[..., None])
    # Anchor the root through the observed body point and its model offset.
    # An inferred ankle remains available to the image-space posture fit.
    measured = weights[..., 0] > np.sqrt(.1)
    if landmark_weights is None:
        for key in keys:
            for name in key.get('inferred', []):
                measured[key['frame'], LANDMARKS.index(name)] = False
    anchor = np.where(measured[:, 3], 3, np.argmax(measured, axis=1))
    missing = ~measured.any(axis=1)
    anchor[missing] = 0
    indices = np.arange(n)
    lifted = unproject(points[indices, anchor], depth, a)
    offsets = body_landmarks(height0, angles0)[indices, anchor]
    roots0 = lifted - np.einsum('nij,nj->ni', rotations, offsets)
    initial = np.r_[np.log(height0), np.c_[roots0, angles0].ravel()]
    def residual(value):
        height = np.exp(value[0]);state = value[1:].reshape(n, 5)
        local = body_landmarks(height, state[:, 3:])
        world = np.einsum('nij,npj->npi', rotations, local)+state[:, None, :3]
        uv = project(world, a)
        anchor_error = (world[indices, anchor]-lifted)/scale
        anchor_error[missing] *= .25
        error = np.c_[((uv-points)*weights/max(h, w)).reshape(n, -1),
                      anchor_error*.08, (state[:, 3:]-angles0)*.025]
        if has_prior.any():
            foot_prior = np.where(has_prior, (uv[:, 3, 1]-prior)/h, 0.)
            error = np.c_[error, .18*foot_prior]
        delta = np.diff(state, n=2, axis=0)/np.array([scale, scale, scale, 1., 1.])
        return np.r_[(error*shown[:, None]).ravel(), (value[0]-np.log(height0))*.1, (delta*smooth[:, None]).ravel()*.2]
    # Broad representation bounds; not a semantic quality test.
    lower = np.r_[np.log(height0*.5), np.tile([-np.inf]*3+[0., -2.9], n)]
    upper = np.r_[np.log(height0*2), np.tile([np.inf]*3+[2.4, 1.], n)]
    fit = least_squares(residual, initial, bounds=(lower, upper),
        jac_sparsity=_sparsity(n, 1, 5, 13 + int(has_prior.any()), 1), max_nfev=80, loss='soft_l1', f_scale=.025)
    state = fit.x[1:].reshape(n, 5);height = float(np.exp(fit.x[0]))
    world = np.einsum('nij,npj->npi', rotations, body_landmarks(height, state[:, 3:]))+state[:, None, :3]
    uv = project(world, a)
    return state[:, :3], height, state[:, 3:], dict(lift='joint coarse body reprojection with shared segment lengths and weak depth/pose priors',
        evaluations=fit.nfev, projected_landmarks_uv=uv.tolist(), amodal_prior_frames=np.flatnonzero(has_prior).tolist(),
        reprojection_rms=float(np.sqrt(np.mean(((uv[shown]-points[shown])/max(h, w))**2))),
        hidden_pose_status='agent coarse hypothesis refined by visible tracks; not recovered anatomy')
