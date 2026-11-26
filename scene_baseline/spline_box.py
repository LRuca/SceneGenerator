"""A shared rectangular section swept along a spatial cubic spline."""
from functools import lru_cache

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from .cage_v4 import faces
from .temporal_occupancy import visible_spans

SCHEMA = 'scene_baseline.spline_box.v1'
CONTROL_COUNT = 24


def fit_curve(points):
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    return CubicSpline(distance / distance[-1], points, bc_type='natural')


def section_dimensions(state):
    if 'section_size' in state:
        return np.asarray(state['section_size'], float)
    return np.full(2, state['side'], dtype=float)


def terminal_length(state):
    """Scale terminal corrections for fixed-length and variable sweeps."""
    fixed = state.get('reference_length')
    if fixed is not None:
        return fixed
    segments = np.diff(np.asarray(state['controls'], float), axis=1)
    return float(np.median(np.linalg.norm(segments, axis=2).sum(1)))


def validate(state, n):
    controls = np.asarray(state['controls'], float)
    normal = np.asarray(state['section_reference'], float)
    if (controls.ndim != 3 or controls.shape[0] != n or controls.shape[2] != 3
            or controls.shape[1] < 3 or not np.isfinite(controls).all()
            or np.any(np.linalg.norm(np.diff(controls, axis=1), axis=2) <= 1e-9)):
        raise ValueError('Spline box needs distinct consecutive spatial control points')
    if (normal.shape != (n, 3) or not np.isfinite(normal).all()
            or not np.allclose(np.linalg.norm(normal, axis=1), 1.)):
        raise ValueError('Spline box needs a unit section reference per frame')
    section = section_dimensions(state)
    if (section.shape != (2,) or not np.isfinite(section).all() or np.any(section <= 0)
            or len(state['state_source']) != n):
        raise ValueError('Spline box requires two positive section dimensions and a source timeline')
    if 'route' in state:
        route = state['route']
        points = np.asarray(route['points'],float)
        progress = np.asarray(route['progress'],float)
        times = np.asarray(route['times_s'],float)
        normal = np.asarray(state.get('ground_normal'),float)
        length = route['length']
        if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 2
                or not np.isfinite(points).all() or np.any(np.linalg.norm(np.diff(points,axis=0),axis=1) <= 0)
                or progress.shape != (n,) or not np.isfinite(progress).all() or np.any(np.diff(progress) < 0)
                or times.shape != (n,) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)
                or normal.shape != (3,) or not np.isclose(np.linalg.norm(normal),1.)
                or not np.isfinite(length) or length <= 0 or route.get('station_sign', 1) not in (-1, 1)
                or not state.get('joint_sweep')):
            raise ValueError('A continuous sweep requires a valid planar route and monotone timeline')
        if route.get('terminal_profile') is not None:
            validate_terminal_profile(route['terminal_profile'], n, length)
    if state.get('terminal_profile') is not None:
        profile = state['terminal_profile']
        if 'route' in state or not state.get('joint_sweep') or profile.get('station_sign') not in (-1, 1):
            raise ValueError('A local terminal profile requires a joint sweep and ordered endpoints')
        validate_terminal_profile(profile, n, terminal_length(state))


def validate_terminal_profile(profile, n, length):
    offsets = np.asarray(profile['offsets'], float)
    taper = np.asarray(profile['taper'], float)
    onset = profile.get('onset', .5)
    if (not isinstance(onset, (float, int)) or not .5 <= onset <= .9
            or offsets.shape != (n, 3) or not np.isfinite(offsets).all()
            or np.any(np.linalg.norm(offsets, axis=1) > length + 1e-6)
            or taper.shape != (n,) or not np.isfinite(taper).all()
            or np.any((taper <= 0) | (taper > 1))):
        raise ValueError('A terminal sweep profile needs bounded offsets and positive taper per frame')



def fit_entity(entity, spec, bundle, ground):
    """Initialize the axis at tracked depth, with a shared height for ground motion."""
    n, height, width = bundle['depth'].shape
    poses = np.asarray(entity['entity_to_world']).copy()
    cameras = bundle['c2w']
    shown = np.asarray(entity.get('exists', entity['renderable']), bool)
    base = poses[:, :3, 3].copy()
    frames = np.array([key['frame'] for key in spec['keys']])
    up = np.asarray(ground, float)
    up = up / np.linalg.norm(up)
    references = cameras[:, :3, 2].copy()
    planar = spec['plane'] == 'ground'
    ground_height = np.median(base[shown] @ up) if planar else None
    samples = np.linspace(0., 1., CONTROL_COUNT)
    observed = []
    sizes = []
    section_samples = []
    measured_sizes = []
    section_holdout = []
    held_out_sections = [key for key in spec.get('review_keys', ()) if 'section_width' in key]
    for key in [*spec['keys'], *held_out_sections]:
        frame = key['frame']
        held_out = frame not in frames
        camera = cameras[frame]
        origin = camera[:3, 3]
        normal = references[frame]
        pixels = np.asarray(key['axis']) * [width, height] - .5
        rays = np.c_[pixels, np.ones(len(pixels))] @ np.linalg.inv(bundle['K'][frame]).T
        directions = rays @ camera[:3, :3].T
        root_depth = ((base[frame] - origin) @ normal) / (directions @ normal)
        if np.any(root_depth <= 0):
            raise ValueError('Spline seed is behind the camera')
        root_points = origin + root_depth[:, None] * directions
        if planar:
            root_points -= ((root_points @ up - ground_height)[:, None] * up)
            # Prefer a true ray/support-plane intersection when the calibrated
            # camera admits one. Learned monocular cameras can place the fitted
            # plane on the back side or make it nearly parallel; in that case
            # retain the source-grounded metric seed rather than creating a
            # kilometre-scale polyline or a point behind the camera.
            denominator = directions @ up
            candidate_depth = np.divide(ground_height-origin@up, denominator,
                                        out=np.full_like(denominator, -1.),
                                        where=np.abs(denominator) >= 1e-7)
            candidate = origin + candidate_depth[:, None] * directions
            candidate -= ((candidate @ up - ground_height)[:, None] * up)
            root_length = np.linalg.norm(np.diff(root_points, axis=0), axis=1).sum()
            candidate_length = np.linalg.norm(np.diff(candidate, axis=0), axis=1).sum()
            usable = (np.all(np.abs(denominator) >= 1e-7) and np.all(candidate_depth > 0)
                      and candidate_length > root_length/3 and candidate_length < root_length*3)
            points = candidate if usable else root_points
        else:
            points = root_points
        curve = fit_curve(points)
        start, stop = key.get('visible_span', [0., 1.])
        u = (samples-start)/(stop-start)
        # Continue only the missing ends along the last observed tangent.
        clipped = u.clip(0., 1.)
        if not held_out:
            observed.append(curve(clipped) + (u-clipped)[:, None]*curve(clipped, 1))
        if 'section_width' in key:
            segment = key.get('section_segment')
            fraction = (.5-start)/(stop-start)
            station = int(np.clip(np.searchsorted(curve.x, fraction), 1, len(pixels)-2))
            delta = pixels[station+1] - pixels[station-1]
            if segment is not None:
                endpoints = np.asarray(segment) * [width, height] - .5
                midpoint = endpoints.mean(0)
                steps = np.diff(pixels, axis=0)
                relative = midpoint - pixels[:-1]
                blend = ((relative * steps).sum(1) / (steps**2).sum(1).clip(1e-8)).clip(0., 1.)
                i = np.linalg.norm(relative - blend[:, None]*steps, axis=1).argmin()
                fraction = (1.-blend[i])*curve.x[i] + blend[i]*curve.x[i+1]
                delta = endpoints[1] - endpoints[0]
            perpendicular = np.array([-delta[1], delta[0]])
            norm = np.linalg.norm(perpendicular)
            if norm > 1e-8:
                if segment is not None:
                    perpendicular, norm = delta, np.linalg.norm(delta)
                else:
                    fraction = curve.x[len(pixels)//2]
                target = section_holdout if held_out else section_samples
                target.append(dict(frame=frame, station=float(start+(stop-start)*fraction),
                                            width=key['section_width']*width/height,
                                            normal=(perpendicular/norm).tolist()))
                if not held_out:
                    measured_sizes.append(key['section_width'] * width * np.median(root_depth) / bundle['K'][frame,0,0])
        if held_out:
            continue
        sizes.append(key.get('section_width', spec['section_width']) * width
                     * np.median(root_depth) / bundle['K'][frame, 0, 0])
    observed = np.asarray(observed)
    part = np.asarray(entity['parts'][0]['canonical_to_entity'])
    length = np.linalg.norm(part[:3, :3], axis=0).max()
    generic = np.zeros((n, CONTROL_COUNT, 3))
    generic[:, :, 0] = length * (samples - .5)
    controls = generic @ poses[:, :3, :3].transpose(0, 2, 1) + base[:, None]
    source = np.full(n, 'unseen', dtype=object)
    for span in visible_spans(shown):
        keep = (frames >= span.start) & (frames < span.stop)
        selected = frames[keep]
        source[span] = 'initial_straight'
        if not selected.size:
            continue
        first, last = selected[[0, -1]]
        keyed = slice(first, last+1)
        controls[keyed] = observed[keep][0]
        if len(selected) > 1:
            controls[keyed] = PchipInterpolator(selected, observed[keep], axis=0)(np.arange(first, last+1))
        for outside, anchor in ((slice(span.start, first), first), (slice(last+1, span.stop), last)):
            # Carry the last measured shape in the original moving frame.
            # Missing bend keys do not invalidate the observed root trajectory.
            local_shape = (controls[anchor]-base[anchor]) @ poses[anchor, :3, :3]
            controls[outside] = local_shape @ poses[outside, :3, :3].transpose(0, 2, 1) + base[outside, None]
            source[outside] = 'tracked_motion_held_shape'
        source[keyed] = 'interpolated'
        source[selected] = 'source_key'
    if planar:
        controls -= ((controls @ up - ground_height)[..., None] * up)
        references[:] = up
    center = controls[:, CONTROL_COUNT//2]
    rotation = poses[:, :3, :3]
    poses[:, :3, 3] = center
    local = (controls - center[:, None]) @ rotation
    normals = np.einsum('ni,nij->nj', references, rotation)
    entity['entity_to_world'] = poses.tolist()
    entity['motion'] = 'deformable'
    entity['deformation'] = dict(schema=SCHEMA, controls=local.tolist(),
                                 section_reference=normals.tolist(),
                                 side=float(np.median(measured_sizes if len(measured_sizes) >= 2 else sizes)), state_source=source.tolist(),
                                 fit_frames=frames.tolist(), section_samples=section_samples)
    if section_holdout:
        entity["deformation"]["section_holdout"] = section_holdout
    if 'section_ratio' in spec:
        side = entity['deformation'].pop('side')
        ratio = np.asarray(spec['section_ratio'])
        entity['deformation']['section_size'] = (side*ratio/np.sqrt(ratio.prod())).tolist()
    if spec.get('length_mode') == 'fixed':
        complete = [curve for curve, key in zip(observed, spec['keys'])
                    if list(key.get('visible_span', [0, 1])) == [0, 1]]
        if complete:
            lengths = np.linalg.norm(np.diff(complete, axis=1), axis=2).sum(1)
        elif spec.get('length_source') == 'partial_axis_tracks':
            lengths = []
            for curve, key in zip(observed, spec['keys']):
                start, end = key.get('visible_span', [0., 1.])
                if end-start >= .55:
                    trace = fit_curve(curve)(np.linspace(start, end, 30))
                    lengths.append(np.linalg.norm(np.diff(trace, axis=0), axis=1).sum()/(end-start))
            if len(lengths) < 3:
                raise ValueError('Shared length requires three long partial traces')
        else:
            raise ValueError('Fixed length requires complete or corroborated partial source traces')
        entity['deformation']['reference_length'] = float(np.median(lengths))
        if len(lengths) >= 3:
            lo, hi = np.quantile(lengths, [.2, .8])
            entity['deformation']['source_length_ratio'] = float(hi / max(lo, 1e-8))
    if spec.get('landmarks'):
        entity['deformation']['landmarks'] = spec['landmarks']
    if spec.get('track_keys'):
        tracks = []
        for key in spec['track_keys']:
            if 'landmarks' in key:
                key = dict(key, stations=[spec['landmarks'][name]['station'] for name in key['landmarks']])
            tracks.append(key)
        entity['deformation']['track_keys'] = tracks
    if planar:
        entity['deformation']['ground_normal'] = up.tolist()
    entity.pop('continuous_motion', None)


def straight_controls(points):
    points = np.asarray(points)
    direction = points[-1] - points[0]
    if np.linalg.norm(direction) < 1e-9:
        direction = points[1] - points[0]
    direction /= np.linalg.norm(direction)
    half_length = np.linalg.norm(np.diff(points, axis=0), axis=1).sum() / 2
    return (points[len(points)//2] + np.linspace(-half_length, half_length, len(points))[:, None]
            * direction)


@lru_cache
def mesh_faces(sections):
    return faces(sections, 4)[:, ::-1]


def world_mesh(entity, frame):
    state = entity['deformation']
    if state.get('joint_sweep'):
        from .spline_joint import mesh_for_scene
        return mesh_for_scene(entity, frame)
    curve = fit_curve(np.asarray(state['controls'][frame]))
    parameter = np.linspace(0., 1., 56)
    centers = curve(parameter)
    tangent = curve(parameter, 1)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True).clip(1e-9)
    reference = np.asarray(state['section_reference'][frame])
    first = reference - tangent[0] * (reference @ tangent[0])
    if np.linalg.norm(first) < 1e-7:
        basis = np.eye(3)[np.argmin(np.abs(tangent[0]))]
        first = basis - tangent[0] * (basis @ tangent[0])
    first /= np.linalg.norm(first)
    normal = [first]
    # Parallel transport keeps sections perpendicular with minimal twist.
    for previous, current in zip(tangent[:-1], tangent[1:]):
        cross = np.cross(previous, current)
        projection = np.cross(cross, normal[-1])
        transported = normal[-1] + projection + np.cross(cross, projection) / max(1 + previous @ current, 1e-9)
        transported -= current * (transported @ current)
        normal.append(transported / np.linalg.norm(transported).clip(1e-9))
    normal = np.asarray(normal)
    binormal = np.cross(tangent, normal)
    signs = np.array([[-1, 1], [1, 1], [1, -1], [-1, -1]])
    normal_size, across_size = section_dimensions(state)
    ring = centers[:, None] + (
        signs[None, :, 0, None]*normal[:, None]*normal_size/2
        + signs[None, :, 1, None]*binormal[:, None]*across_size/2)
    pose = np.asarray(entity['entity_to_world'][frame])
    return ring.reshape(-1, 3) @ pose[:3, :3].T + pose[:3, 3], mesh_faces(len(parameter))
