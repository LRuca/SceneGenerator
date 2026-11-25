"""Evaluate a bounded translation of a source-fitted rigid actor on finite terrain."""

from collections import defaultdict

import cv2
import numpy as np
import torch
from scipy.optimize import least_squares

from .event_review import surface_contact_check
from .geometry import render_parts, scene_parts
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
    specs = {e['id']: e.get('rigid_pose') for e in spatial.get('entities', ())}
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
                        samples[actor['id']][t].append((part, np.asarray(anchors), surfaces[key], row['uv']))
    return [_refine_actor(scene, entities[eid], bundle, by_frame, specs[eid], masks[eid])
            for eid, by_frame in samples.items()]


def _refine_actor(scene, actor, bundle, contacts, spec, mask):
    from .interaction_refinement import CONTACT_IMAGE_TOLERANCE

    source_points = rigid_source_points(actor, spec)
    if not source_points:
        return dict(entity=actor['id'], status='missing_rigid_landmarks')
    pose = np.asarray(actor['entity_to_world'])
    camera, intrinsics = bundle['c2w'], bundle['K']
    n, h, w = mask.shape
    image_wh = np.array([w, h])
    image_tolerance = max(3., CONTACT_IMAGE_TOLERANCE * min(image_wh))
    displacement = np.zeros((n, 3))
    limits = np.zeros(n)
    by_frame = {}
    for t, rows in contacts.items():
        values = []
        for part, anchors, (surface, triangles), uv in rows:
            matrix = pose[t] @ np.asarray(part['canonical_to_entity'])
            points = anchors @ matrix[:3, :3].T + matrix[:3, 3]
            unit = np.linalg.norm(matrix[:3, 1])
            values.append((part['kind'], matrix, anchors, surface, triangles, uv, points, unit))
        by_frame[t] = values
        limits[t] = .5 * np.median([row[-1] for row in values])

    def landmark_error(t, shift):
        local, uv, weight = source_points[t]
        world = local @ pose[t, :3, :3].T + pose[t, :3, 3] + shift
        return (project(world, camera[t], intrinsics[t]) - uv * image_wh) * np.sqrt(weight[:, None])

    for t, rows in by_frame.items():
        def residual(shift):
            errors = [shift / limits[t] * .35]
            if t in source_points:
                errors.append(landmark_error(t, shift).ravel() / image_tolerance)
            for _, _, _, surface, triangles, uv, points, unit in rows:
                xyz = points + shift
                support = surface['canonical_to_world']
                local = (xyz - support[:3, 3]) @ support[:3, :3]
                gap, overflow = surface_contact(torch.from_numpy(local), triangles)
                pixel = project(xyz[:1], camera[t], intrinsics[t])[0]
                errors.extend([gap.numpy() / (.08 * unit), overflow.numpy() / (.03 * unit),
                               (pixel - uv * image_wh) / image_tolerance])
            return np.concatenate(errors)

        fit = least_squares(residual, displacement[t], bounds=(-limits[t], limits[t]),
                            loss='soft_l1', max_nfev=25)
        displacement[t] = fit.x / max(1., np.linalg.norm(fit.x) / limits[t])

    # Feather each correction into neighboring visible frames, never across a gap.
    corrected = displacement.copy()
    shown = np.asarray(actor['renderable'], bool)
    for t in np.flatnonzero(shown):
        if t in contacts:
            continue
        neighbors = [displacement[i] for i in (t - 1, t + 1) if 0 <= i < n and i in contacts]
        if neighbors:
            corrected[t] = np.sum(neighbors, axis=0) / (len(neighbors) + 1)

    def contact_results(delta):
        report = []
        for t, rows in by_frame.items():
            for kind, matrix, anchors, surface, triangles, uv, _, _ in rows:
                moved = matrix.copy()
                moved[:3, 3] += delta[t]
                report.append(surface_contact_check(
                    dict(kind=kind, canonical_to_world=moved), surface, anchors,
                    triangles=triangles, source=(uv, camera[t], intrinsics[t], image_wh)))
        return report

    frames = np.flatnonzero(np.linalg.norm(corrected, axis=1) > 1e-9)
    width = min(160, w)
    height = max(1, round(h * width / w))
    sx, sy = width / w, height / h
    raster = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
    occupancy = {}
    for t in frames:
        parts = scene_parts(scene, t)
        owned = [part for part in parts if part['entity_id'] == actor['id']]
        others = [part for part in parts if part['entity_id'] != actor['id']]
        K = raster @ intrinsics[t]
        background = render_parts(others, K, camera[t], height, width)[0]
        observed = cv2.resize(mask[t].astype(np.uint8), (width, height),
                              interpolation=cv2.INTER_AREA) > 0
        occupancy[t] = (owned, background, observed, K)

    def occupancy_iou(delta):
        scores = []
        for t, (parts, background, observed, K) in occupancy.items():
            if not observed.any():
                continue
            moved = []
            for part in parts:
                matrix = np.array(part['canonical_to_world'])
                matrix[:3, 3] += delta[t]
                moved.append(dict(part, canonical_to_world=matrix))
            depth = render_parts(moved, K, camera[t], height, width)[0]
            visible = depth < background
            scores.append(np.count_nonzero(observed & visible) / np.count_nonzero(observed | visible))
        return np.asarray(scores)

    baseline = np.zeros_like(corrected)
    first = contact_results(baseline)
    initial_iou = occupancy_iou(baseline)
    baseline_matches = np.array([row['matches'] for row in first])
    keys = sorted(set(frames) & source_points.keys())
    initial_landmarks = np.array([np.linalg.norm(landmark_error(t, baseline[t])) for t in keys])
    trials = []
    best = None
    for fraction in (1., .5, .25):
        delta = fraction * corrected
        results = contact_results(delta)
        matches = np.array([row['matches'] for row in results])
        difference = occupancy_iou(delta) - initial_iou
        worst_iou = float(difference.min(initial=0.))
        mean_iou = float(difference.mean()) if len(difference) else 0.
        landmarks = np.array([np.linalg.norm(landmark_error(t, delta[t])) for t in keys])
        worst_landmark = float((landmarks-initial_landmarks).max(initial=0.))
        preserved = bool(len(difference) and not np.any(baseline_matches & ~matches)
                         and mean_iou >= -.01 and worst_iou >= -.04
                         and worst_landmark <= max(2., .004 * min(image_wh)))
        count = int(matches.sum())
        trials.append(dict(fraction=fraction, matching_contacts=count, mean_iou_delta=mean_iou,
                           worst_iou_delta=worst_iou, worst_landmark_delta_px=worst_landmark,
                           preserved=preserved))
        ranking = (count, mean_iou, -worst_landmark)
        if preserved and count > baseline_matches.sum() and (best is None or ranking > best[0]):
            best = ranking, delta
    if best is not None:
        adjusted = pose.copy()
        adjusted[:, :3, 3] += best[1]
        actor['entity_to_world'] = adjusted.tolist()
    return dict(entity=actor['id'], status='adjusted' if best else 'protected',
                contact_count=len(first), baseline_matching_contacts=int(baseline_matches.sum()),
                matching_contacts=best[0][0] if best else int(baseline_matches.sum()), trials=trials)
