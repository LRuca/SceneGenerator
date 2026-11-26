"""Refit ambiguous static assembly depth against observed occlusion order."""
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import cv2
import numpy as np
from scipy.stats import qmc

from .geometry import rays, render_parts, scene_parts
from .scene import load_scene, validate_scene
from .storage import new_run, reference, verify, write_json
from .structure_refinement import polygon_mask


@dataclass
class Evidence:
    frame: int
    origin: np.ndarray
    directions: np.ndarray
    depth: np.ndarray
    regions: dict


def relations_for(groups):
    observed, fixed = defaultdict(list), set()
    for group in groups:
        for phase in group['phases']:
            fixed.update(event['object'] for event in phase.get('passage_events', ()))
            for row in phase['relations']:
                if row['kind'] in ('supported_by', 'traverses'):
                    fixed.add(row['object'])
                if row['kind'] == 'occludes' and row.get('basis') == 'observed' and row.get('source_regions'):
                    observed[row['object']].append((row['subject'], False, row['source_regions']))
                    observed[row['subject']].append((row['object'], True, row['source_regions']))
    return observed, fixed


def collect(scene, bundle, masks, rows):
    _, h, w = bundle['depth'].shape
    width = min(w, 160)
    height = max(1, round(h * width / w))
    sx, sy = width / w, height / h
    transform = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1.]])
    K = transform @ bundle['K']
    cameras = bundle['c2w']
    patches = defaultdict(list)
    for actor, front, regions in rows:
        if actor in masks:
            for row in regions:
                patches[actor, row['frame']].append((front, polygon_mask(row['polygon'], height, width)))

    @lru_cache(maxsize=12)
    def parts(frame):
        return scene_parts(scene, frame)

    samples = []
    for actor in sorted({actor for actor, _ in patches}):
        for t, mask in enumerate(masks[actor]):
            if not mask.any():
                continue
            own = [part for part in parts(t) if part['entity_id'] == actor]
            if not own:
                continue
            depth = render_parts(own, K[t], cameras[t], height, width)[0]
            positive = cv2.resize(mask.astype('uint8'), (width, height), interpolation=cv2.INTER_NEAREST_EXACT) > 0
            supported = np.isfinite(depth)
            guard = positive & supported
            regions = {'source_visible': guard}
            for front in (False, True):
                areas = [region for flag, region in patches[actor, t] if flag == front]
                if not areas:
                    continue
                visible = ~positive if front else positive
                witnesses = np.logical_or.reduce(areas) & supported & visible
                if witnesses.sum() >= 2:
                    regions['structure_front' if front else 'structure_back'] = witnesses
            if not any(region.any() for region in regions.values()):
                continue
            origin, directions = rays(K[t], cameras[t], height, width)
            indices = {}
            for name, region in regions.items():
                pixels = np.flatnonzero(region)
                limit = 512 if name == 'source_visible' else 96
                if len(pixels) > limit:
                    pixels = pixels[np.linspace(0, len(pixels) - 1, limit).round().astype(int)]
                indices[name] = pixels
            selected = np.unique(np.concatenate(list(indices.values())))
            indices = {name: np.searchsorted(selected, pixels) for name, pixels in indices.items()}
            samples.append(Evidence(t, origin, directions[selected], depth.ravel()[selected], indices))
    return samples


def visibility_score(matrix, evidence):
    from .geometry import ray_interval

    inv = np.linalg.inv(matrix)
    out = []
    for sample in evidence:
        origin = sample.origin @ inv[:3, :3].T + inv[:3, 3]
        depth = ray_interval(origin, sample.directions @ inv[:3, :3].T, 'box')[0]
        foreground = depth < sample.depth
        frame = {}
        for name, pixels in sample.regions.items():
            if not len(pixels):
                continue
            if name == 'structure_back':
                count = (np.isfinite(depth[pixels]) & ~foreground[pixels]).sum()
            else:
                count = foreground[pixels].sum()
            frame[name] = float(count / len(pixels))
        out.append(frame)
    return out


def corner_observations(spec, bundle):
    _, h, w = bundle['depth'].shape
    keys = []
    for key in spec['keyframes']:
        t = key['frame']
        if not key.get('corners'):
            continue
        points = np.asarray([row['local'] for row in key['corners']])
        uv = np.asarray([row['uv'] for row in key['corners']])
        camera = np.linalg.inv(bundle['c2w'][t])
        keys.append((t, points, uv, bundle['K'][t] @ camera[:3], np.array([w, h])))
    return keys


def projection_errors(matrix, corners):
    result = []
    for _, local, uv, project, wh in corners:
        world = local @ matrix[:3, :3].T + matrix[:3, 3]
        xyz = np.c_[world, np.ones(len(world))] @ project.T
        predicted = (xyz[:, :2] / np.maximum(xyz[:, 2:], 1e-6) + .5) / wh
        low, high = uv < 0, uv > 1
        exact = ~(low | high).any(1)
        error = np.where(exact[:, None], predicted - uv, 0.)
        error = np.where(low, np.maximum(predicted, 0.), error)
        error = np.where(high, np.minimum(predicted - 1., 0.), error)
        distance = np.linalg.norm(error * wh, axis=1)
        result.append((distance[exact], distance[~exact]))
    return result


def fit_box(matrix, samples, corners, anchor, image_wh):
    """Search a shared depth and extent on training frames, then replay held-out evidence."""
    ordered = sorted({row.frame for row in samples if 'structure_back' in row.regions})
    if len(ordered) < 3:
        return None, dict(status='insufficient_independent_depth_order')
    visible_corner_frames = [t for t, _, uv, _, _ in corners if ((uv >= 0) & (uv <= 1)).all(1).any()]
    if len(set(visible_corner_frames)) < 2:
        return None, dict(status='insufficient_visible_structure_views')
    reserved_corners = set(visible_corner_frames[1::2])
    holdout = set(ordered[1::3]) | reserved_corners
    corner_training_frames = set(visible_corner_frames) - reserved_corners
    holdout.update(row.frame for row in samples if row.frame not in ordered
                   and row.frame not in corner_training_frames and row.frame % 3 == 1)
    holdout.update(t for t, *_ in corners if t not in ordered
                   and t not in corner_training_frames and t % 3 == 1)
    train = [row for row in samples if row.frame not in holdout]
    held = [row for row in samples if row.frame in holdout]
    if not any('structure_back' in row.regions for row in train) or not any('structure_back' in row.regions for row in held):
        return None, dict(status='insufficient_disjoint_order_frames')
    training_corners = [row for row in corners if row[0] not in holdout]
    held_corners = [row for row in corners if row[0] in holdout]
    initial = [visibility_score(matrix, split) for split in (train, held)]
    baseline_corners = [projection_errors(matrix, split) for split in (training_corners, held_corners)]
    extent = np.linalg.norm(matrix[:3, :3], axis=0)
    tolerance = max(3., .012 * max(image_wh))

    def shape(parameters):
        depth, x, y, z, horizontal, vertical = parameters
        candidate = matrix.copy()
        candidate[:3, :3] *= depth * np.array([x, y, z])
        move = matrix[:3, :3] @ [horizontal, vertical, 0.]
        candidate[:3, 3] = anchor + depth * (matrix[:3, 3] + move - anchor)
        return candidate

    def measures(base, proposed, before_corners, after_corners):
        keys = ('structure_back', 'structure_front')
        base_scores = [old[key] for old in base for key in keys if key in old]
        proposed_scores = [new[key] for new in proposed for key in keys if key in new]
        blockers = np.asarray([row.get('source_visible', 0.) for row in proposed])
        old_blockers = np.asarray([row.get('source_visible', 0.) for row in base])
        visibility_gain = float((old_blockers - blockers).mean())
        regressed = bool(np.any(blockers > old_blockers + .025))
        old_exact = np.concatenate([x for x, _ in before_corners]) if before_corners else np.array([])
        new_exact = np.concatenate([x for x, _ in after_corners]) if after_corners else np.array([])
        old_clipped = np.concatenate([x for _, x in before_corners]) if before_corners else np.array([])
        new_clipped = np.concatenate([x for _, x in after_corners]) if after_corners else np.array([])
        exact_excess = float(np.max(new_exact - old_exact, initial=0.))
        exact_gain = float((old_exact - new_exact).mean()) if len(old_exact) else 0.
        bounds_excess = float((np.percentile(new_clipped, 90) - np.percentile(old_clipped, 90)) if len(new_clipped) else 0.)
        order_gain = float(np.mean(proposed_scores) - np.mean(base_scores)) if base_scores else 0.
        lost = any(old >= .5 and new + .10 < old for old, new in zip(base_scores, proposed_scores))
        return dict(order_gain=order_gain, visibility_gain=visibility_gain,
                    source_visibility_regressed=regressed, previous_order_lost=lost,
                    visible_corner_regression_px=exact_excess, visible_corner_mean_gain_px=exact_gain,
                    boundary_p90_regression_px=bounds_excess,
                    before_order=float(np.mean(base_scores)) if base_scores else None,
                    after_order=float(np.mean(proposed_scores)) if base_scores else None)

    def preserved(row):
        return (not row['source_visibility_regressed'] and not row['previous_order_lost']
                and row['visible_corner_regression_px'] <= tolerance
                and row['boundary_p90_regression_px'] <= tolerance)

    baseline = initial[0]
    if all(row.get('structure_back', 1.) >= .75 for row in baseline):
        return None, dict(status='no_source_order_conflict')
    grid = ((depth, width, 1., thickness, 0., 0.) for depth, width, thickness in
            product((.85, 1.15, 1.35, 1.55, 1.8, 2.05), (.6, .8, 1., 1.15), (.55, .8, 1., 1.15)))
    bounds = np.asarray([[.8, .55, .55, .5, -.35, -.35], [2.1, 1.25, 1.25, 1.2, .35, .35]])
    random = qmc.scale(qmc.Sobol(d=6, scramble=True, seed=17).random_base2(8), *bounds)
    def assess(values):
        candidate = shape(values)
        report = measures(baseline, visibility_score(candidate, train), baseline_corners[0],
                          projection_errors(candidate, training_corners))
        if not preserved(report) or report['order_gain'] < .15:
            return None
        perturbation = np.linalg.norm(np.asarray(values) - [1., 1., 1., 1., 0., 0.])
        corner_gain = np.clip(report['visible_corner_mean_gain_px'] / max(image_wh), -.10, .10)
        # Favor slack on witnessed image boundaries. A candidate right at
        # the tolerance can displace a clipped structure in other views.
        boundary_regret = max(0., report['boundary_p90_regression_px']) / tolerance
        rank = (report['order_gain'] + report['visibility_gain'] + corner_gain
                - .16 * boundary_regret - .045 * perturbation, -perturbation)
        return rank, np.asarray(values), candidate, report

    best = None
    for values in (*grid, *random):
        trial = assess(values)
        if trial and (best is None or trial[0] > best[0]):
            best = trial
    if best:
        for step in (.12, .06, .03):
            for direction in np.r_[np.eye(len(bounds[0])), -np.eye(len(bounds[0]))]:
                values = np.clip(best[1] + direction * step, *bounds)
                trial = assess(values)
                if trial and trial[0] > best[0]:
                    best = trial
    report = dict(status='no_source_preserving_candidate', training_frames=sorted({row.frame for row in train}),
                  held_out_occlusion_frames=sorted({row.frame for row in held if 'structure_back' in row.regions}),
                  held_out_visible_corner_frames=[t for t in visible_corner_frames if t in holdout])
    if best is None:
        return None, report
    _, values, candidate, training = best
    validation = measures(initial[1], visibility_score(candidate, held), baseline_corners[1],
                          projection_errors(candidate, held_corners))
    accepted = preserved(validation) and validation['order_gain'] >= .10
    report.update(status='accepted' if accepted else 'held_out_evidence_rejected',
                  depth_factor=float(values[0]),
                  dimension_factors=(np.linalg.norm(candidate[:3, :3], axis=0) / extent).tolist(),
                  training=training, held_out=validation)
    return (candidate if accepted else None), report


def refine(scene_path, specs, groups, out):
    scene, _, bundle = load_scene(scene_path)
    observed, fixed = relations_for(groups)
    eligible = {item['entity']: item for item in specs
                if item['entity'] in observed and item['entity'] not in fixed
                and item.get('unsegmented_background') and not item.get('attachment')
                and len(item['parts']) == 1 and item['parts'][0]['kind'] == 'box'}
    if not eligible or not scene.get('source_masks'):
        return scene_path
    with np.load(verify(scene['source_masks']), allow_pickle=False) as data:
        masks = dict(zip(data['ids'].tolist(), data['masks']))
    trial = deepcopy(scene)
    reports = {}
    for entity in trial['entities']:
        eid = entity['id']
        if eid not in eligible or entity['initialization'].get('representation') != 'oriented_assembly':
            continue
        spec = eligible[eid]
        rows = observed[eid]
        frames = [row['frame'] for actor, front, regions in rows if actor in masks and not front for row in regions]
        if len(set(frames)) < 3:
            continue
        part, = entity['parts']
        pose = np.asarray(entity['entity_to_world'][0])
        local = np.asarray(part['canonical_to_entity'])
        if not np.allclose(local[:3, 3], 0.) or not np.allclose(spec['parts'][0]['size'], 1.):
            continue
        matrix = pose @ local
        samples = collect(trial, bundle, masks, rows)
        w, h = bundle['depth'].shape[:0:-1]
        corners = corner_observations(spec, bundle)
        anchor = bundle['c2w'][sorted(set(frames))[len(set(frames)) // 2], :3, 3]
        candidate, report = fit_box(matrix, samples, corners, anchor, [w, h])
        reports[eid] = report
        if candidate is None:
            continue
        pose[:3, 3] = candidate[:3, 3]
        size = np.linalg.norm(candidate[:3, :3], axis=0)
        local[:3, :3] = pose[:3, :3].T @ candidate[:3, :3]
        entity['entity_to_world'][0] = pose.tolist()
        part['canonical_to_entity'] = local.tolist()
        entity['initialization']['visibility_refit_size'] = size.tolist()
    if not reports:
        return scene_path
    folder = new_run(out)
    write_json(folder / 'report.json', dict(input_scene=reference(scene_path), assemblies=reports))
    if not any(row['status'] == 'accepted' for row in reports.values()):
        return scene_path
    validate_scene(trial, len(bundle['depth']))
    result = folder / 'scene.json'
    write_json(result, trial)
    return result
