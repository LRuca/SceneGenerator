"""A constant square section swept along a spatial cubic spline."""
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
    side = state['side']
    if not np.isfinite(side) or side <= 0 or len(state['state_source']) != n:
        raise ValueError('Spline box needs a positive section side and a source timeline')


def fit_entity(entity, spec, bundle, ground):
    """Lift the visible trace in the declared plane at the tracked root depth."""
    n, height, width = bundle['depth'].shape
    poses = np.asarray(entity['entity_to_world']).copy()
    cameras = bundle['c2w']
    shown = np.asarray(entity.get('exists', entity['renderable']), bool)
    base = poses[:, :3, 3].copy()
    frames = np.array([key['frame'] for key in spec['keys']])
    up = np.asarray(ground, float)
    up = up / np.linalg.norm(up)
    references = cameras[:, :3, 2].copy()
    if spec['plane'] == 'ground':
        references[:] = up
    samples = np.linspace(0., 1., CONTROL_COUNT)
    observed = []
    sizes = []
    section_samples = []
    for key in spec['keys']:
        frame = key['frame']
        camera = cameras[frame]
        origin = camera[:3, 3]
        normal = references[frame]
        pixels = np.asarray(key['axis']) * [width, height] - .5
        rays = np.c_[pixels, np.ones(len(pixels))] @ np.linalg.inv(bundle['K'][frame]).T
        directions = rays @ camera[:3, :3].T
        denominator = directions @ normal
        if np.any(np.abs(denominator) < 1e-7):
            raise ValueError('Spline evidence is parallel to the declared fitting plane')
        depth = ((base[frame] - origin) @ normal) / denominator
        if np.any(depth <= 0):
            raise ValueError('Spline evidence intersects the declared plane behind the camera')
        curve = fit_curve(origin + depth[:, None] * directions)
        observed.append(curve(samples))
        if 'section_width' in key:
            tangent = curve(curve.x[len(pixels)//2], 1)
            point = curve(curve.x[len(pixels)//2])
            camera_points = (np.stack((point, point + tangent*.005)) - origin) @ camera[:3,:3]
            projected = camera_points @ bundle['K'][frame].T
            delta = np.diff(projected[:,:2] / projected[:,2:], axis=0)[0]
            perpendicular = np.array([-delta[1], delta[0]])
            norm = np.linalg.norm(perpendicular)
            if norm > 1e-8:
                section_samples.append(dict(frame=frame, station=float(curve.x[len(pixels)//2]),
                                            width=key['section_width']*width/height,
                                            normal=(perpendicular/norm).tolist()))
        sizes.append(key.get('section_width', spec['section_width']) * width
                     * np.median(depth) / bundle['K'][frame, 0, 0])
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
        time = np.arange(span.start, span.stop).clip(selected[0], selected[-1])
        controls[span] = observed[keep][0]
        if len(selected) > 1:
            controls[span] = PchipInterpolator(selected, observed[keep], axis=0)(time)
        source[span] = 'held_key'
        source[selected[0]:selected[-1]+1] = 'interpolated'
        source[selected] = 'source_key'
    center = controls[:, CONTROL_COUNT//2]
    rotation = poses[:, :3, :3]
    poses[:, :3, 3] = center
    local = (controls - center[:, None]) @ rotation
    normals = np.einsum('ni,nij->nj', references, rotation)
    entity['entity_to_world'] = poses.tolist()
    entity['motion'] = 'deformable'
    entity['deformation'] = dict(schema=SCHEMA, controls=local.tolist(),
                                 section_reference=normals.tolist(),
                                 side=float(np.median(sizes)), state_source=source.tolist(),
                                 fit_frames=frames.tolist(), section_samples=section_samples)
    entity.pop('continuous_motion', None)


def straight_controls(points):
    points = np.asarray(points)
    direction = points[-1] - points[0]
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
    # Parallel transport keeps square sections perpendicular with minimal twist.
    for previous, current in zip(tangent[:-1], tangent[1:]):
        cross = np.cross(previous, current)
        projection = np.cross(cross, normal[-1])
        transported = normal[-1] + projection + np.cross(cross, projection) / max(1 + previous @ current, 1e-9)
        transported -= current * (transported @ current)
        normal.append(transported / np.linalg.norm(transported).clip(1e-9))
    normal = np.asarray(normal)
    binormal = np.cross(tangent, normal)
    signs = np.array([[-1, 1], [1, 1], [1, -1], [-1, -1]])
    ring = centers[:, None] + state['side']/2 * (
        signs[None, :, 0, None]*normal[:, None] + signs[None, :, 1, None]*binormal[:, None])
    pose = np.asarray(entity['entity_to_world'][frame])
    return ring.reshape(-1, 3) @ pose[:3, :3].T + pose[:3, 3], mesh_faces(len(parameter))
