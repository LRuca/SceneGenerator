"""Evaluate a bounded translation of a source-fitted rigid actor on finite terrain."""

from collections import defaultdict
from functools import lru_cache

import cv2
import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .contact_geometry import contact_cost, sampled_patch
from .event_review import surface_contact_check
from .geometry import render_parts, scene_parts
from .image_track import review_track
from .rigid_facing import review_facing_track
from .terrain import contact_triangles, has_independent_rigid_pose, surface_contact, validate_mesh


def project(points, camera, intrinsics):
    xyz = (points - camera[:3, 3]) @ camera[:3, :3]
    uv = xyz @ intrinsics.T
    return uv[:, :2] / np.maximum(xyz[:, 2:], 1e-6) + .5


def rigid_source_points(actor, spec):
    if not spec:
        return {}
    parts = {part['id']: part for part in actor['parts']}
    template = spec.get('parts', ())
    if template:
        sizes = [np.linalg.norm(np.asarray(parts[part['id']]['canonical_to_entity'])[:3, :3], axis=0)
                 / part['size'] for part in template if part['id'] in parts]
        if len(sizes) != len(template) or not np.allclose(sizes, sizes[0]):
            return {}
        size = sizes[0]
    elif len(parts) == 1:
        size = np.linalg.norm(np.asarray(next(iter(parts.values()))['canonical_to_entity'])[:3, :3], axis=0)
    else:
        return {}
    return {row['frame']: (
        np.asarray([p['local'] for p in row['points']]) * size,
        np.asarray([p['uv'] for p in row['points']]),
        np.asarray([p.get('weight', 1.) for p in row['points']]))
        for row in (*spec.get('keys', ()), *spec.get('anchors', ()))}


def refine_terrain_poses(scene, bundle, groups, spatial, masks):
    """Keep the protected pose unless source evidence and final contact checks support a change."""
    entities = {e['id']: e for e in scene['entities']}
    tracks = [(e['id'], track) for e in spatial.get('entities', ()) for track in e.get('image_tracks', ())]
    specs = {e['id']: e.get('rigid_pose') for e in spatial.get('entities', ())}
    facing = [(e['id'], specs[e['id']]['front_axis'], track) for e in spatial.get('entities', ())
              for track in e.get('facing_tracks', ())]
    samples = defaultdict(lambda: defaultdict(list))
    surfaces = {}
    for group in groups:
        for phase in group['phases']:
            for rel in phase['relations']:
                if rel['kind'] != 'supported_by' or rel['basis'] != 'observed' or not rel.get('source_contacts'):
                    continue
                actor, support = entities[rel['subject']], entities[rel['object']]
                if actor['id'] not in masks or not specs.get(actor['id']) or not has_independent_rigid_pose(actor):
                    continue
                target = next(p for p in support['parts'] if p['id'] == rel['object_part'])
                if target['kind'] != 'terrain' or support['motion'] != 'static':
                    continue
                key = (support['id'], target['id'])
                if key not in surfaces:
                    vertices, faces = validate_mesh(target)
                    surface = dict(kind='cage', canonical_to_world=np.asarray(support['entity_to_world'][0]))
                    surfaces[key] = (surface, contact_triangles(torch.from_numpy(vertices), torch.from_numpy(faces)))
                part = next(p for p in actor['parts'] if p['id'] == rel['subject_part'])
                anchors = rel.get('subject_anchors', [rel.get('subject_anchor')])
                for row in rel['source_contacts']:
                    t = row['frame']
                    if actor['renderable'][t] and support['renderable'][t]:
                        samples[actor['id']][t].append((part, np.asarray(anchors), surfaces[key], row['uv'],
                                                        rel.get('contact_patch')))
    return [_refine_actor(scene, entities[eid], bundle, by_frame, specs[eid], masks[eid], tracks, facing)
            for eid, by_frame in samples.items()]


def _refine_actor(scene, actor, bundle, contacts, spec, mask, tracks, facing):
    from .interaction_refinement import CONTACT_IMAGE_TOLERANCE

    source_points = rigid_source_points(actor, spec)
    if not source_points:
        return dict(entity=actor['id'], status='missing_rigid_landmarks')
    pose = np.asarray(actor['entity_to_world'])
    camera, intrinsics = bundle['c2w'], bundle['K']
    n, h, w = mask.shape
    image_wh = np.array([w, h])
    image_tolerance = max(3., CONTACT_IMAGE_TOLERANCE * min(image_wh))
    displacement = np.zeros((n, 5))
    limits = np.zeros(n)
    by_frame = {}
    for t, rows in contacts.items():
        values = []
        for part, anchors, (surface, triangles), uv, patch in rows:
            matrix = pose[t] @ np.asarray(part['canonical_to_entity'])
            candidates = sampled_patch(anchors[0], patch) if patch and part['kind'] == 'box' else anchors
            points = candidates @ matrix[:3, :3].T + matrix[:3, 3]
            unit = np.linalg.norm(matrix[:3, 1])
            values.append((part['kind'], matrix, anchors, surface, triangles, uv, patch, points, unit))
        by_frame[t] = values
        limits[t] = .5 * np.median([row[-1] for row in values])

    def pose_adjustment(t, shift):
        adjustment = np.eye(4)
        adjustment[:3, 3] = shift[:3]
        if len(shift) > 3 and np.any(shift[3:]):
            axes = pose[t, :3, :3]
            origin = pose[t, :3, 3]
            tilt = Rotation.from_rotvec([shift[3], 0., shift[4]]).as_matrix()
            rotation = axes @ tilt @ np.linalg.inv(axes)
            adjustment[:3, :3] = rotation
            adjustment[:3, 3] += origin - rotation @ origin
        return adjustment

    def landmark_error(t, adjustment):
        local, uv, weight = source_points[t]
        moved = adjustment @ pose[t]
        world = local @ moved[:3, :3].T + moved[:3, 3]
        return (project(world, camera[t], intrinsics[t]) - uv * image_wh) * np.sqrt(weight[:, None])

    def residual(t, shift):
        adjustment = pose_adjustment(t, shift)
        errors = [shift[:3] / limits[t] * .35, shift[3:] * 2.]
        if t in source_points:
            errors.append(landmark_error(t, adjustment).ravel() / image_tolerance)
        for _, _, _, surface, triangles, uv, patch, points, unit in by_frame[t]:
            xyz = points @ adjustment[:3, :3].T + adjustment[:3, 3]
            support = surface['canonical_to_world']
            local = (xyz - support[:3, 3]) @ support[:3, :3]
            gap, overflow = surface_contact(torch.from_numpy(local), triangles)
            pixels = project(xyz, camera[t], intrinsics[t])
            pixel_error = (pixels - uv * image_wh) / image_tolerance
            gaps, outside = gap.numpy() / unit, overflow.numpy() / unit
            if patch and len(points) > 1:
                z = (xyz - camera[t, :3, 3]) @ camera[t, :3, 2]
                distance = np.where(z > 1e-5, np.linalg.norm(pixel_error, axis=1), np.inf)
                index = np.argmin(contact_cost(gaps, outside, distance))
                gaps, outside, pixel_error = gaps[index:index+1], outside[index:index+1], pixel_error[index:index+1]
            errors.extend([gaps / .08, outside / .03, pixel_error[0]])
        return np.concatenate(errors)

    for t in by_frame:
        fit = least_squares(lambda shift: residual(t, shift), displacement[t, :3], bounds=(-limits[t], limits[t]),
                            loss='soft_l1', max_nfev=25)
        displacement[t, :3] = fit.x / max(1., np.linalg.norm(fit.x) / limits[t])

    # Each evidence frame has its own correction and shared, visible neighbors.
    shown = np.asarray(actor['renderable'], bool)

    def time_window(t, shift):
        window = np.zeros_like(displacement)
        window[t, :len(shift)] = shift
        for neighbor in (t - 1, t + 1):
            if 0 <= neighbor < n and shown[neighbor] and neighbor not in contacts:
                touching = sum(i in contacts for i in (neighbor - 1, neighbor + 1))
                window[neighbor, :len(shift)] = shift / (touching + 1)
        return window

    windows = {t: time_window(t, displacement[t]) for t in sorted(by_frame)}
    corrected = np.sum(list(windows.values()), axis=0)

    @lru_cache(maxsize=256)
    def frame_contacts(t, shift):
        report = []
        adjustment = pose_adjustment(t, shift)
        for kind, matrix, anchors, surface, triangles, uv, patch, _, _ in by_frame[t]:
            moved = adjustment @ matrix
            report.append(surface_contact_check(
                dict(kind=kind, canonical_to_world=moved), surface, anchors,
                triangles=triangles, source=(uv, camera[t], intrinsics[t], image_wh), patch=patch))
        return report

    def contact_results(delta):
        return [row for t in by_frame for row in frame_contacts(t, tuple(delta[t]))]

    active = np.any([np.linalg.norm(window, axis=1) > 1e-9 for window in windows.values()], axis=0)
    tilt_frames = {t for t, rows in by_frame.items() if len(rows) > 1}
    for t in tilt_frames:
        active |= np.any(time_window(t, np.ones(5)), axis=1)
    frames = np.flatnonzero(active)
    tracks = [(eid, track) for eid, track in tracks if any(active[row['frame']] for row in track['samples'])]
    facing = [(eid, axis, track) for eid, axis, track in facing if any(active[row['frame']] for row in track['samples'])]
    audit_frames = {row['frame'] for value in (*tracks, *facing) for row in value[-1]['samples']}
    # Review action samples at the same raster size as the final event audit.
    width = 160 if tracks or facing else min(160, w)
    height = max(1, round(h * width / w))
    sx, sy = width / w, height / h
    raster = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
    raster_inputs = {}
    observed_masks = {}
    entity_labels = {e['id']: i for i, e in enumerate(scene['entities'])}
    actor_label = entity_labels[actor['id']]
    facing_poses = {e['id']: np.asarray(e['entity_to_world']) for e in scene['entities']
                    if any(e['id'] == eid for eid, _, _ in facing)}
    for t in sorted(set(frames) | audit_frames):
        parts = scene_parts(scene, t)
        owned = [i for i, part in enumerate(parts) if part['entity_id'] == actor['id']]
        others = [i for i, part in enumerate(parts) if part['entity_id'] != actor['id']]
        K = raster @ intrinsics[t]
        background, indices = render_parts([parts[i] for i in others], K, camera[t], height, width)
        background_order = np.asarray([*others, len(parts)])[indices]
        background_labels = np.asarray([entity_labels[p['entity_id']] for p in parts] + [-1])[background_order]
        raster_inputs[t] = ([parts[i] for i in owned], owned, background, background_order, background_labels, K)
        if active[t]:
            observed = cv2.resize(mask[t].astype(np.uint8), (width, height), interpolation=cv2.INTER_AREA) > 0
            if observed.any():
                observed_masks[t] = observed

    @lru_cache(maxsize=256)
    def visible_labels(t, shift):
        parts, owned, background, background_order, background_labels, K = raster_inputs[t]
        adjustment = pose_adjustment(t, shift)
        moved = [dict(part, canonical_to_world=adjustment @ part['canonical_to_world']) for part in parts]
        depth, indices = render_parts(moved, K, camera[t], height, width)
        order = np.asarray([*owned, -1])[indices]
        visible = (depth < background) | ((indices >= 0) & (depth == background) & (order < background_order))
        return np.where(visible, actor_label, background_labels)

    def frame_iou(t, shift):
        observed = observed_masks[t]
        visible = visible_labels(t, shift) == actor_label
        return np.count_nonzero(observed & visible) / np.count_nonzero(observed | visible)

    def occupancy_iou(delta):
        return np.asarray([frame_iou(t, tuple(delta[t])) for t in observed_masks])

    def projection_checks(delta):
        passed = set()
        for eid, track in tracks:
            samples = {row['frame']: visible_labels(row['frame'], tuple(delta[row['frame']])) == entity_labels[eid]
                       for row in track['samples']}
            positions, changes = review_track(track, samples, np.array([width, height]))
            key = (eid, track['action_ids'][0], 'image')
            passed.update((*key, row['frame']) for row in positions if row['matches'])
            passed.update((*key, *row['frames']) for row in changes if row['matches'])
        for eid, axis, track in facing:
            target = pose.copy() if eid == actor['id'] else facing_poses[eid]
            seen = {}
            for row in track['samples']:
                t = row['frame']
                seen[t] = np.count_nonzero(visible_labels(t, tuple(delta[t])) == entity_labels[eid]) >= 8
                if eid == actor['id']:
                    target[t] = pose_adjustment(t, delta[t]) @ pose[t]
            samples, changes = review_facing_track(track, target, camera, axis, seen)
            key = (eid, track['action_ids'][0], 'facing')
            passed.update((*key, row['frame']) for row in samples if row['matches'])
            passed.update((*key, *row['frames']) for row in changes if row['matches'])
        return passed

    baseline = np.zeros_like(corrected)
    first = contact_results(baseline)
    initial_iou = occupancy_iou(baseline)
    baseline_matches = np.array([row['matches'] for row in first])
    baseline_projection = projection_checks(baseline)
    keys = sorted(set(frames) & source_points.keys())
    initial_landmarks = np.array([np.linalg.norm(landmark_error(t, pose_adjustment(t, baseline[t]))) for t in keys])
    def assess(delta):
        results = contact_results(delta)
        matches = np.array([row['matches'] for row in results])
        difference = occupancy_iou(delta) - initial_iou
        worst_iou = float(difference.min(initial=0.))
        mean_iou = float(difference.mean()) if len(difference) else 0.
        landmarks = np.array([np.linalg.norm(landmark_error(t, pose_adjustment(t, delta[t]))) for t in keys])
        worst_landmark = float((landmarks - initial_landmarks).max(initial=0.))
        projected = projection_checks(delta)
        lost_projection = sorted(baseline_projection - projected)
        checked = set(np.flatnonzero(np.linalg.norm(delta, axis=1) > 1e-9)) & contacts.keys()
        preserved = bool(checked <= observed_masks.keys() and not np.any(baseline_matches & ~matches)
                         and mean_iou >= -.01 and worst_iou >= -.04
                         and worst_landmark <= max(2., .004 * min(image_wh)) and not lost_projection)
        return dict(matching_contacts=int(matches.sum()), mean_iou_delta=mean_iou,
                    worst_iou_delta=worst_iou, worst_landmark_delta_px=worst_landmark,
                    matching_projection_checks=len(projected), lost_projection_checks=lost_projection,
                    preserved=preserved)

    def rank(report):
        return (report['matching_contacts'], report['matching_projection_checks'], report['mean_iou_delta'],
                -report['worst_landmark_delta_px'])

    fractions = (1., .5, .25)
    trials = []
    best = assess(baseline)
    delta = baseline
    chosen_windows = {}
    for fraction in fractions:
        candidate = fraction * corrected
        report = assess(candidate)
        trials.append(dict(fraction=fraction, **report))
        if (report['preserved'] and report['matching_contacts'] > baseline_matches.sum()
                and rank(report) > rank(best)):
            delta, best = candidate, report
            chosen_windows = dict.fromkeys(windows, ('unconstrained', fraction))

    # Try each time window independently when the full correction fails the source checks.
    local_delta, local_best, local_windows = baseline, assess(baseline), {}
    def choose_window(window, scales, current, count):
        best_trial = None
        for fraction in scales:
            candidate = current + fraction * window
            report = assess(candidate)
            if (report['preserved'] and report['matching_contacts'] > count
                    and (best_trial is None or rank(report) > rank(best_trial[2]))):
                best_trial = fraction, candidate, report
        return best_trial

    for frame, window in windows.items():
        count = local_best['matching_contacts']
        direction = 'unconstrained'
        decision = choose_window(window, fractions, local_delta, count)
        if decision is None and not all(row['matches'] for row in frame_contacts(frame, tuple(local_delta[frame]))):
            # A normal-only correction can close a gap without shifting along the road.
            normal = np.mean([row[3]['canonical_to_world'][:3, 2] for row in by_frame[frame]], axis=0)
            length = np.linalg.norm(normal)
            if length > 1e-9:
                normal /= length
                shift = normal * (displacement[frame, :3] @ normal)
                magnitude = np.linalg.norm(shift)
                scales = [scale for scale in (.5, 1., 1.5, 2.) if 1e-9 < scale * magnitude <= limits[frame]]
                direction = 'support_normal'
                decision = choose_window(time_window(frame, shift), scales, local_delta, count)
        if frame in tilt_frames:
            # Multiple witnessed contacts can distinguish a tilt from a shared translation.
            trial_delta = decision[1] if decision else local_delta
            if not all(row['matches'] for row in frame_contacts(frame, tuple(trial_delta[frame]))):
                limit = np.r_[[limits[frame]] * 3, [.13, .13]]
                for seed in (0., -.07, .07):
                    fit = least_squares(lambda shift: residual(frame, shift), [0., 0., 0., seed, 0.],
                                        bounds=(-limit, limit), loss='soft_l1', max_nfev=45)
                    shift = fit.x.copy()
                    shift[:3] /= max(1., np.linalg.norm(shift[:3]) / limits[frame])
                    shift[3:] /= max(1., np.linalg.norm(shift[3:]) / .13)
                    tilt_trial = choose_window(time_window(frame, shift), fractions, local_delta, count)
                    if tilt_trial and (decision is None or rank(tilt_trial[2]) > rank(decision[2])):
                        direction, decision = 'tilt', tilt_trial
        if decision:
            fraction, local_delta, local_best = decision
            local_windows[frame] = direction, fraction
    if rank(local_best) > rank(best):
        delta, best, chosen_windows = local_delta, local_best, local_windows
    if chosen_windows:
        actor['entity_to_world'] = [(pose_adjustment(t, shift) @ pose[t]).tolist()
                                    for t, shift in enumerate(delta)]
    return dict(entity=actor['id'], status='adjusted' if chosen_windows else 'protected',
                contact_count=len(first), baseline_matching_contacts=int(baseline_matches.sum()),
                matching_contacts=best['matching_contacts'], trials=trials,
                chosen_windows=[dict(frame=frame, direction=direction, fraction=fraction)
                                for frame, (direction, fraction) in chosen_windows.items()],
                selected=best)
