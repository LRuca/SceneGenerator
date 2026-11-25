"""Fit local visibility changes to source-backed frame edges and occluders."""
import copy
from collections import defaultdict
import time

import numpy as np

from .geometry import part_mesh, render_parts, scene_parts
from .scene import load_scene, validate_scene
from .storage import new_run, read_json, reference, verify, write_json


SIDES = {'left': (0, -1), 'right': (0, 1), 'top': (1, -1), 'bottom': (1, 1)}


def edge_candidates(mask, gaps):
    """Use a contiguous, moving edge silhouette from an already selected track."""
    n, h, w = mask.shape
    boxes = {}
    for t, image in enumerate(mask):
        y, x = np.nonzero(image)
        if x.size:
            boxes[t] = np.array([x.min(), y.min(), x.max()+1, y.max()+1])
    observed = np.array([t in boxes for t in range(n)])
    flips = np.flatnonzero(observed[1:] != observed[:-1])
    candidates, unresolved = [], []
    for t in flips:
        entering = bool(observed[t+1])
        name, step = ('reappearance', 1) if entering else ('disappearance', -1)
        visible = int(t+1 if entering else t)
        hidden = visible-step
        nearby = next((gap for gap in gaps if gap['frames'][0] <= hidden <= gap['frames'][1]
                       or abs(gap['frames'][int(entering)]-hidden) <= 2), None)
        if nearby and name in nearby:
            continue
        if any(gap['frames'][0] <= visible <= gap['frames'][1] and gap is not nearby for gap in gaps):
            continue
        run = []
        for k in range(visible, visible+6*step, step):
            if k not in boxes:
                break
            run.append(k)
        first = boxes[visible]
        edge_distances = [first[0], w-first[2], first[1], h-first[3]]
        sides = [side for side, d in zip(SIDES, edge_distances) if d <= 1]
        if len(sides) == 1 and len(run) >= 3 and (nearby is None or nearby['basis'] == 'offscreen'):
            side = sides[0]
            axis, sign = SIDES[side]
            inward = -sign*np.array([boxes[k][axis]+boxes[k][axis+2] for k in run])/2
            if inward[-1]-inward[0] >= 2 and np.count_nonzero(np.diff(inward) > 0) >= 2:
                bound = 0 if sign < 0 else (w,h)[axis]
                edge_index = axis if sign < 0 else axis+2
                rows = [dict(frame=hidden, visible_box=None)]
                for k in run:
                    box = boxes[k]
                    rows.append(dict(frame=k, visible_box=(box/[w,h,w,h]).tolist(),
                                     partial=bool(abs(box[edge_index]-bound) <= 1)))
                candidates.append((name, dict(cause='frame_edge', side=side,
                    evidence='Reviewed mask shows a contiguous crossing at the image edge',
                    samples=sorted(rows, key=lambda row: row['frame']))))
                continue
        unresolved.append(dict(transition=name, frames=sorted([hidden, visible]),
                               reason='mask_transition_without_clear_frame_edge_evidence'))
    return candidates, unresolved


def validate_event(event, name, boundary, n, entity_id):
    cause = event.get('cause')
    if (cause not in ('frame_edge', 'occluder') or event.get('side') not in SIDES
            or not event.get('evidence')):
        raise ValueError('A visibility transition needs a boundary, side and source evidence')
    if cause == 'occluder' and (not event.get('occluder') or event['occluder'] == entity_id):
        raise ValueError('An occlusion transition needs a distinct foreground entity')
    if 'occluders' in event and (event['occluder'] not in event['occluders'] or
            any(not isinstance(eid, str) or eid == entity_id for eid in event['occluders'])):
        raise ValueError('Invalid source occluder union')
    samples = event.get('samples', [])
    frames = [sample.get('frame') for sample in samples]
    if (len(frames) < 2 or any(type(t) is not int or not 0 <= t < n for t in frames)
            or frames != list(range(frames[0], frames[-1]+1))
            or (frames[-1] if name == 'disappearance' else frames[0]) != boundary):
        raise ValueError('Transition frames must adjoin their unseen boundary')
    for sample in samples:
        hidden = sample['frame'] == boundary
        if hidden and sample.get('visible_box') is None:
            continue
        box = np.asarray(sample.get('visible_box'), float)
        if hidden or box.shape != (4,) or not np.isfinite(box).all() or not (
                (box[:2] >= 0).all() and (box[2:] <= 1).all() and (box[2:] > box[:2]).all()):
            raise ValueError('Use a source-visible image box, or null at the hidden endpoint')
        if 'partial' in sample and type(sample['partial']) is not bool:
            raise ValueError('Partial visibility is a boolean source annotation')


def validate_crop_span(crop, parts, shown):
    """Only require individual part evidence where the source resolves it."""
    hidden = set(crop.get('hidden_parts', []))
    part = crop.get('visible_part')
    samples = crop.get('samples', [])
    frames = [sample.get('frame') for sample in samples]
    if (crop.get('side') not in SIDES or not crop.get('evidence') or part not in parts
            or part in hidden or not hidden <= parts or not frames
            or any(type(t) is not int or not 0 <= t < len(shown) or not shown[t] for t in frames)
            or frames != list(range(frames[0], frames[-1]+1))
            or any(type(row.get('extent')) not in (float, int) or not 0 < row['extent'] <= 1
                   for row in samples)):
        raise ValueError('A crop span needs sequential positive frames and evidence for its part projection')


def fit_crop_span(entity, crop, a, intrinsics, h, w):
    """Fit the source-visible part and keep the stated hidden parts outside the crop."""
    axis, side = SIDES[crop['side']]
    size = (w,h)[axis]
    pad = max(w,h)//3+1
    parts_ids = [part['id'] for part in entity['parts']]
    observed = parts_ids.index(crop['visible_part'])
    hidden = [parts_ids.index(part) for part in crop.get('hidden_parts', [])]
    indices = [row['frame'] for row in crop['samples']]
    roots = np.asarray(entity['entity_to_world'])
    shifts = np.arange(-pad+1,pad)
    penalties, predictions, directions = [], [], []
    for row in crop['samples']:
        t = row['frame']
        camera = a['c2w'][t]
        parts = scene_parts(dict(entities=[entity]), t)
        if not parts:
            return 'proxy_not_available'
        z = (roots[t,:3,3]-camera[:3,3])@camera[:3,2]
        direction = camera[:3,axis]*z/intrinsics[t,axis,axis]

        def projection(indices):
            vertices = np.concatenate([part_mesh(parts[i])[0] for i in indices])
            coordinates = (vertices-camera[:3,3])@camera[:3,:3]
            if coordinates[:,2].min() <= 0 or z <= 0:
                return None
            point = (coordinates@intrinsics[t].T)[:,axis]/coordinates[:,2]+.5
            # Each vertex has its own pixel displacement under the same 3D translation.
            return point, point[None]+shifts[:,None]*(z/coordinates[:,2])[None]

        def edge(pixels):
            return pixels.max(-1) if side < 0 else size-pixels.min(-1)

        observed_projection = projection([observed])
        hidden_projection = projection(hidden) if hidden else None
        if observed_projection is None or (hidden and hidden_projection is None):
            return 'boundary_geometry_behind_camera'
        points, trials = observed_projection
        extent = edge(trials)
        thickness = max(np.ptp(points), 3)
        goal = max(row['extent']*size, 1.)
        error = (extent-goal)**2/thickness**2
        # A visible part should keep a rasterizable strip even for subpixel source annotations.
        error += 8*(np.maximum(1.-extent,0)/thickness)**2
        if hidden_projection is not None:
            error += 6*(np.maximum(edge(hidden_projection[1]),0)/thickness)**2
        penalties.append(error+.02*(shifts/max(size*.1,3))**2)
        predictions.append(np.mean(points))
        directions.append(direction)
    chosen = smooth_candidates(penalties, shifts, predictions, max(size*.035,2))
    roots[indices,:3,3] += np.asarray(directions)*chosen[:,None]
    entity['entity_to_world'] = roots.tolist()
    return 'fitted'


def interval(mask, axis):
    coordinates = np.where(mask)[1-axis]
    return (int(coordinates.min()), int(coordinates.max())+1) if coordinates.size else None


def match_scores(depth, blocker, shifts, axis, side, target, edge, pad, partial=False, *, cross_target=None):
    """Score translated image support against the selected physical boundary."""
    h, w = blocker.shape
    size = (w, h)[axis]
    span = interval(np.isfinite(depth), axis)
    if span is None:
        return np.full(len(shifts), np.inf)
    scores = []
    width = max(span[1]-span[0], 3)
    total = np.isfinite(depth).sum()
    for shift in shifts:
        x = pad-int(shift) if axis == 0 else pad
        y = pad-int(shift) if axis == 1 else pad
        cropped = depth[y:y+h, x:x+w]
        support = np.isfinite(cropped)
        visible = support & (cropped < blocker)
        extent = interval(visible, axis)
        if target is None:
            if edge:
                inside = span[1]+shift-pad if side < 0 else size-(span[0]+shift-pad)
                # Place only the leading edge just beyond the crop.
                error = (max(inside, 0)+.2*max(-inside, 0))/width
            else:
                # For a declared occlusion, the projected body must remain inside the crop.
                error = 8*(1-(support & ~visible).sum()/total)
        elif extent is None:
            # A source-positive key needs an actual visible silhouette.
            error = 3
        else:
            error = sum(abs(a-b) for a,b in zip(extent,target))/width
            if cross_target is not None:
                transverse = interval(visible, 1-axis)
                target_size = max(3., cross_target[1]-cross_target[0])
                error += .65*sum(abs(a-b) for a,b in zip(transverse,cross_target))/target_size
            if partial:
                fraction = min(.8, (target[1]-target[0])/width)
                error += 2*abs(visible.sum()/total-fraction)
                if visible.sum() == total:
                    error += .5
        scores.append(error)
    return np.asarray(scores)


def smooth_candidates(costs, shifts, predicted, scale, motion_direction=0):
    """Select image offsets jointly, with a small prior on world velocity."""
    costs = np.asarray(costs)
    screen = np.asarray(predicted)[:, None]+shifts[None, :]
    scores = costs[0]
    parents = []
    for i in range(1, len(costs)):
        displacement = screen[i][None, :]-screen[i-1][:, None]
        velocity_error = (displacement-(predicted[i]-predicted[i-1]))/scale
        scores_by_parent = scores[:, None]+.24*velocity_error**2
        if motion_direction:
            scores_by_parent += 6*(np.maximum(0, -motion_direction*displacement)/scale)**2
        parents.append(scores_by_parent.argmin(axis=0))
        scores = costs[i]+scores_by_parent.min(axis=0)
    chosen = [int(scores.argmin())]
    for parent in reversed(parents):
        chosen.append(int(parent[chosen[-1]]))
    return shifts[chosen[::-1]]


def fit_boundary(scene, entity, event, name, a, intrinsics, h, w, *, reserved_frames=None, fixed_frames=()):
    roots = np.asarray(entity['entity_to_world'])
    samples = event['samples']
    frames = np.asarray([row['frame'] for row in samples])
    i = 0 if name == 'reappearance' else -1
    toward_visible = 1 if i == 0 else -1
    hidden = frames[i]
    adjacent = hidden+toward_visible
    times = a['times_s']
    axis, side = SIDES[event['side']]
    size = (w,h)[axis]
    pad = max(w,h)//3+1
    shifts = np.arange(-pad+1, pad)
    extended = intrinsics.copy()
    extended[:, :2, 2] += pad
    crop = np.s_[pad:pad+h, pad:pad+w]
    edge = event['cause'] == 'frame_edge'
    foreground = event.get('occluders', [event.get('occluder')])
    blockers = [item for item in scene['entities'] if item['id'] in foreground]
    if not edge and not blockers:
        return dict(status='missing_occluder_geometry')

    baseline = roots.copy()
    neighbor = adjacent+toward_visible
    baseline[hidden] = roots[adjacent]
    if 0 <= neighbor < len(roots) and entity['renderable'][neighbor]:
        velocity = (roots[neighbor,:3,3]-roots[adjacent,:3,3])/(times[neighbor]-times[adjacent])
        baseline[hidden,:3,3] += velocity*(times[hidden]-times[adjacent])
    proxy = dict(entity, entity_to_world=baseline.tolist(), renderable=[True]*len(times))
    if 'exists' in proxy:
        proxy['exists'] = list(entity['exists'])
        proxy['exists'][hidden] = True
    costs, directions, predicted, contexts = [], [], [], []
    for sample, frame in zip(samples, frames):
        camera = a['c2w'][frame]
        own = scene_parts(dict(entities=[proxy]), int(frame))
        depth, _ = render_parts(own, extended[frame], camera, h+2*pad, w+2*pad)
        box = sample['visible_box']
        # A source-positive fragment must remain visible against every scene
        # part. A hidden key may only be justified by its source witnesses.
        foreground_parts = (scene_parts(dict(entities=blockers), int(frame)) if box is None else
                            [part for part in scene_parts(scene, int(frame)) if part['entity_id'] != entity['id']])
        blocker, _ = render_parts(foreground_parts, intrinsics[frame], camera, h, w)
        z = (baseline[frame,:3,3]-camera[:3,3])@camera[:3,2]
        if not np.isfinite(depth).any() or z <= 0 or (not edge and not np.isfinite(blocker).any()):
            return dict(status='boundary_geometry_outside_fitting_view')
        target = None if box is None else (box[axis]*size, box[axis+2]*size)
        cross_size = (w,h)[1-axis]
        cross_target = None if box is None else (box[1-axis]*cross_size, box[3-axis]*cross_size)
        score = match_scores(depth, blocker, shifts, axis, side, target, edge, pad,
                             sample.get('partial', False), cross_target=cross_target)
        if target is None and not edge:
            # Prefer the declared side if the blocker covers many possible poses.
            limit = interval(np.isfinite(blocker), axis)[0 if side < 0 else 1]
            span = interval(np.isfinite(depth), axis)
            near = span[0 if side < 0 else 1]+shifts-pad
            score += .10*np.abs(near-limit)/max(span[1]-span[0], 3)
        cost = score+.12*(shifts/(.10*size))**2
        if frame != hidden and frame in fixed_frames:
            cost[shifts != 0] = np.inf
        costs.append(cost)
        directions.append(camera[:3,axis]*z/intrinsics[frame,axis,axis])
        predicted.append(float(np.mean(interval(np.isfinite(depth), axis)))-pad)
        contexts.append((camera, blocker, target))

    # Give the mask-supported window a gradual handoff to the existing trajectory.
    if reserved_frames is not None:
        window_size = len(frames)
        anchor = frames[-1] if toward_visible > 0 else frames[0]
        camera = a['c2w'][anchor]
        local = camera[:3,:3].T @ (baseline[anchor,:3,3]-camera[:3,3])
        uv = intrinsics[anchor] @ local
        projection_offset = predicted[-1 if toward_visible > 0 else 0]-uv[axis]/uv[2]
        for t in range(1, 4):
            k = hidden+toward_visible*(window_size-1+t)
            if not 0 <= k < len(times) or k in reserved_frames or not entity['renderable'][k]:
                break
            camera = a['c2w'][k]
            local = camera[:3,:3].T @ (baseline[k,:3,3]-camera[:3,3])
            if local[2] <= 0:
                break
            uv = intrinsics[k] @ local
            predicted.append(float(uv[axis]/uv[2] + projection_offset))
            costs.append((.6*t)*(shifts/max(size*.035,2))**2)
            directions.append(camera[:3,axis]*local[2]/intrinsics[k,axis,axis])
            frames = np.append(frames, k)
        order = np.argsort(frames)
        direction = -side if name == 'reappearance' else side
        chosen = smooth_candidates(np.asarray(costs)[order], shifts, np.asarray(predicted)[order],
                                   max(size*.035,2), direction)[np.argsort(order)]
    else:
        chosen = smooth_candidates(costs, shifts, predicted, max(size*.035, 2))
    corrected = baseline[frames].copy()
    corrected[:, :3, 3] += np.asarray(directions)*chosen[:, None]
    roots[frames] = corrected
    # Screen translations approximate the change at each part's own depth.
    # Verify the hidden endpoint with the exact perspective renderer.
    camera, blocker, _ = contexts[i]
    geometric_hidden = False
    visible_at_endpoint = None
    for offset in (0, -1, 1, -2, 2, -3, 3, -4, 4):
        roots[hidden,:3,3] = corrected[i,:3,3]+directions[i]*offset
        proxy['entity_to_world'] = roots.tolist()
        endpoint, _ = render_parts(scene_parts(dict(entities=[proxy]), int(hidden)),
                                   extended[hidden], camera, h+2*pad, w+2*pad)
        support = np.isfinite(endpoint)
        exposed = np.isfinite(endpoint[crop]) & (endpoint[crop] < blocker)
        visible_at_endpoint = int(exposed.sum())
        inside_crop = int(support[crop].sum())
        valid_position = inside_crop == 0 if edge else inside_crop == support.sum()
        if support.any() and valid_position and visible_at_endpoint == 0:
            geometric_hidden = True
            chosen[i] += offset
            break
    if not geometric_hidden:
        roots[hidden] = baseline[hidden]
    entity['entity_to_world'] = roots.tolist()
    for frame in frames:
        entity['renderable'][int(frame)] = int(frame) != int(hidden) or geometric_hidden
    if 'exists' in entity and geometric_hidden:
        entity['exists'][int(hidden)] = True
        entity['state_source'][int(hidden)] = 'source_occlusion_boundary'

    diagnostics = []
    for frame, shift, (camera, blocker, target) in zip(frames, chosen, contexts):
        parts = scene_parts(dict(entities=[dict(entity, renderable=[True]*len(times))]), int(frame))
        depth, _ = render_parts(parts, extended[frame], camera, h+2*pad, w+2*pad)
        full = interval(np.isfinite(depth), axis)
        visible = np.isfinite(depth[crop]) & (depth[crop] < blocker)
        diagnostics.append(dict(frame=int(frame), target_axis_interval=target,
                                total_axis_interval=None if full is None else [v-pad for v in full],
                                visible_axis_interval=interval(visible, axis),
                                visible_pixels=int(visible.sum()), screen_shift_px=int(shift)))
    return dict(status='fitted' if geometric_hidden else 'unresolved_hidden_endpoint',
                geometric_hidden=geometric_hidden, frames=diagnostics)


def bridge_occlusion(scene, entity, gap, a, intrinsics, h, w):
    exit_event, enter_event = gap.get('disappearance', {}), gap.get('reappearance', {})
    occluder = exit_event.get('occluder')
    if (gap['basis'] != 'occluded' or not occluder or enter_event.get('occluder') != occluder
            or exit_event['side'] == enter_event['side']):
        return 'unknown'
    first, last = gap['frames']
    if not (entity['renderable'][first] and entity['renderable'][last]):
        return 'unresolved_endpoints'
    if last-first < 2:
        return 'endpoints_only'
    roots = np.asarray(entity['entity_to_world'])
    times = a['times_s']
    portion = (times[first:last+1]-times[first])/(times[last]-times[first])
    roots[first:last+1,:3,3] = (1-portion[:,None])*roots[first,:3,3]+portion[:,None]*roots[last,:3,3]
    proxy = dict(entity, entity_to_world=roots.tolist(), renderable=[True]*len(times))
    blockers = [item for item in scene['entities'] if item['id'] == occluder]
    for t in range(first+1, last):
        camera = a['c2w'][t]
        body, _ = render_parts(scene_parts(dict(entities=[proxy]), t), intrinsics[t], camera, h, w)
        foreground, _ = render_parts(scene_parts(dict(entities=blockers), t), intrinsics[t], camera, h, w)
        if not np.isfinite(body).any() or np.any(body < foreground):
            return 'interpolation_visible_or_offscreen'
    entity['entity_to_world'] = proxy['entity_to_world']
    entity['renderable'][first+1:last] = [True]*(last-first-1)
    return 'plausible_behind_same_occluder'


def bridge_source_timeline(scene, entity, gap, observations, a, intrinsics, h, w):
    """Try a bracketed rigid trajectory supported by multiple source occluders."""
    from scipy.spatial.transform import Rotation, Slerp

    start, end = gap['frames']
    first, last = start - 1, end + 1
    if (gap['basis'] not in ('unresolved_path', 'occluded') or first < 0 or last >= len(observations)
            or entity['motion'] != 'rigid' or 'continuous_motion' in entity
            or not observations[first]['visible_pixels'] or not observations[last]['visible_pixels']):
        return 'unresolved_path'
    frame_blockers = [{r['subject'] for r in row['occluders']} for row in observations]
    transition = 'occluders' in gap.get('disappearance', {}) and 'occluders' in gap.get('reappearance', {})
    if transition:
        first, last = start, end
        if not entity['renderable'][first] or not entity['renderable'][last] or first == last:
            return 'unresolved_endpoints'
        frame_blockers[first].update(gap['disappearance']['occluders'])
        frame_blockers[last].update(gap['reappearance']['occluders'])
    # A single isolated report must not turn a long mask gap into rendered occupancy.
    anchored = [t for t in range(first, last + 1) if frame_blockers[t]]
    if not anchored or anchored[0] > start or anchored[-1] < end:
        return 'no_bracketing_source_occlusion'
    blockers = {other['id']: other for other in scene['entities'] if other['id'] != entity['id']}
    shapes = np.asarray(entity['entity_to_world']).copy()
    elapsed = a['times_s'][start:end+1]
    endpoints = a['times_s'][[first, last]]
    u = (elapsed - endpoints[0]) / np.diff(endpoints)[0]
    shapes[start:end+1, :3, 3] = (1-u[:, None])*shapes[first, :3, 3] + u[:, None]*shapes[last, :3, 3]
    shapes[start:end+1, :3, :3] = Slerp(
        endpoints, Rotation.from_matrix(shapes[[first, last], :3, :3]))(elapsed).as_matrix()
    shown = list(entity['renderable'])
    shown[start:end+1] = [True]*(end-start+1)
    proposal = dict(entity, entity_to_world=shapes.tolist(), renderable=shown, exists=shown)
    accepted = []
    for t in range(start, end + 1):
        adjacent = [index for index in anchored if abs(t-index) <= 1]
        names = set().union(*(frame_blockers[index] for index in adjacent))
        if transition:
            before = max(i for i in anchored if i <= t)
            after = min(i for i in anchored if i >= t)
            names |= frame_blockers[before] | frame_blockers[after]
        names &= blockers.keys()
        if not names:
            return 'no_local_source_occlusion'
        camera = a['c2w'][t]
        body, _ = render_parts(scene_parts(dict(entities=[proposal]), t), intrinsics[t], camera, h, w)
        front_parts = scene_parts(dict(entities=[blockers[eid] for eid in sorted(names)]), t)
        depth, labels = render_parts(front_parts, intrinsics[t], camera, h, w)
        silhouette = np.isfinite(body)
        if not silhouette.any() or np.any(body[silhouette] < depth[silhouette]):
            return 'interpolation_visible_or_offscreen'
        accepted.append(dict(frame=t, occluders=sorted({front_parts[j]['entity_id']
                                                       for j in np.unique(labels[silhouette]) if j >= 0})))
    entity['entity_to_world'] = proposal['entity_to_world']
    entity['renderable'] = shown
    if 'exists' in entity:
        entity['exists'] = shown
        entity['state_source'][start:end+1] = ['source_bracketed_occlusion_interpolation']*(end-start+1)
    return accepted


def refine(scene_path, hypotheses, out, width=256, *, scan_masks=False, groups=()):
    start = time.monotonic()
    source, _, a = load_scene(scene_path)
    scene = copy.deepcopy(source)
    _, h, w = a['depth'].shape
    height = round(width*h/w)
    transform = np.array([[width/w,0,(width/w-1)/2],[0,height/h,(height/h-1)/2],[0,0,1.]])
    intrinsics = transform @ a['K']
    entities = {entity['id']: entity for entity in scene['entities']}
    reports = []
    gaps = []
    specs = {spec['id']: spec for spec in hypotheses.get('entities', [])}
    masks = {}
    blocker_updates, fragment_updates = [], []
    if scan_masks:
        manifest = read_json(verify(scene['masks_manifest']))
        with np.load(verify(manifest['data']), allow_pickle=False) as data:
            masks = dict(zip(data['ids'].tolist(), data['masks']))
    from .occlusion_boundary import refine_blockers, refine_fragments

    contact_frames = defaultdict(set)
    for group in groups:
        for phase in group['phases']:
            for rel in phase['relations']:
                if rel['kind'] == 'supported_by' and rel.get('basis') == 'observed':
                    for eid in (rel['subject'],rel['object']):
                        contact_frames[eid].update(rel['evidence_frames'])

    for spec in specs.values():
        entity = entities[spec['id']]
        for invisible in spec.get('unseen_intervals', []):
            for name in ('disappearance', 'reappearance'):
                if name not in invisible:
                    continue
                event = invisible[name]
                if entity['motion'] == 'static':
                    outcome = dict(status='static_root')
                else:
                    updates = refine_blockers(scene, entity, event, a, intrinsics, height, width,
                                              masks, protected=contact_frames)
                    blocker_updates.extend(updates)
                    outcome = fit_boundary(scene, entity, event, name, a, intrinsics, height, width,
                                           fixed_frames=contact_frames[entity['id']])
                    fragment_updates.extend(refine_fragments(scene, entity, event, a, intrinsics, height, width,
                                                            masks, contact_frames[entity['id']]))
                reports.append(dict(entity=entity['id'], transition=name, cause=event['cause'],
                                    side=event['side'], occluder=event.get('occluder'), **outcome))
            if (entity['motion'] != 'static' and ('disappearance' in invisible or 'reappearance' in invisible)
                    and 'occluders' not in invisible.get('disappearance', {})):
                status = bridge_occlusion(scene, entity, invisible, a, intrinsics, height, width)
                gaps.append(dict(entity=entity['id'], frames=invisible['frames'], status=status))
    source_observations = hypotheses.get('source_observations', {})
    for eid, observations in source_observations.items():
        for gap in specs[eid].get('unseen_intervals', []):
            if (gap.get('disappearance') or gap.get('reappearance')) and 'occluders' not in gap.get('disappearance', {}):
                continue
            outcome = bridge_source_timeline(scene, entities[eid], gap, observations, a, intrinsics, height, width)
            gaps.append(dict(entity=eid, frames=gap['frames'],
                             status=outcome if isinstance(outcome, str) else 'source_bracketed_occlusion',
                             owners=None if isinstance(outcome, str) else outcome))
    crop_reports = []
    for eid, spec in specs.items():
        for crop in spec.get('crop_spans', []):
            status = fit_crop_span(entities[eid], crop, a, intrinsics, height, width)
            crop_reports.append(dict(entity=eid, frames=[row['frame'] for row in crop['samples']], status=status))
    review = []
    for entity_id, mask in masks.items():
        entity = entities.get(entity_id)
        if not entity or entity['motion'] == 'static' or 'state_source' in entity:
            continue
        spec = specs.get(entity_id, {})
        intervals = spec.get('unseen_intervals', [])
        candidates, unresolved = edge_candidates(mask, intervals)
        review.extend(dict(entity=entity_id, **item) for item in unresolved)
        manual_frames = {row['frame'] for gap in intervals
                         for name in ('disappearance', 'reappearance')
                         for row in gap.get(name, {}).get('samples', [])}
        source_keys = {key['frame'] for key in spec.get('keyframes', [])}
        source_keys.update(row['frame'] for crop in spec.get('crop_spans', []) for row in crop['samples'])
        for name, event in candidates:
            sample_frames = [row['frame'] for row in event['samples']]
            missing = next(row['frame'] for row in event['samples'] if row['visible_box'] is None)
            if missing in source_keys:
                review.append(dict(entity=entity_id, transition=name, frames=sample_frames,
                                   reason='mask_absence_conflicts_with_source_key', source_frame=missing))
                continue
            if manual_frames.intersection(sample_frames):
                continue
            trial = copy.deepcopy(entity)
            outcome = fit_boundary(scene, trial, event, name, a, intrinsics, height, width,
                                   reserved_frames=manual_frames | source_keys)
            if outcome['status'] == 'fitted' and all(row['visible_pixels'] > 0
                    for row in outcome['frames'] if row['target_axis_interval'] is not None):
                entity.update(trial)
            else:
                review.append(dict(entity=entity_id, transition=name, frames=sample_frames,
                                   reason=outcome['status'] if outcome['status'] != 'fitted'
                                   else 'source_positive_silhouette_unmatched'))
            reports.append(dict(entity=entity_id, transition=name, cause=event['cause'],
                                side=event['side'], evidence_source='reviewed_mask', **outcome))
    validate_scene(scene, len(a['times_s']))
    output = new_run(out)
    write_json(output/'scene.json', scene)
    write_json(output/'visibility_report.json', dict(input_scene=reference(scene_path),
        frames_hw=[height,width], transitions=reports, gaps=gaps, crop_spans=crop_reports,
        blocker_updates=blocker_updates, fragment_updates=fragment_updates, review=review, seconds=time.monotonic()-start,
        metrics_role='advisory_only'))
    return output/'scene.json'
