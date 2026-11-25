"""Source-bound single-curvature occupancy and an equal-pose straight comparison."""
import copy

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

from .cage_v4 import faces
from .storage import new_run, reference, write_json
from .temporal_occupancy import visible_spans

SCHEMA = 'scene_baseline.arc_box.v1'


def axis_points(length, bend, fractions):
    distance = np.asarray(fractions) * length
    angle = bend * np.asarray(fractions)
    return np.stack((distance * np.sinc(angle / np.pi), np.zeros_like(distance),
                     distance * angle / 2 * np.sinc(angle / (2*np.pi))**2), axis=-1)


def bend_limit(size):
    # Keep the inside radius positive and the swept solid free of wraparound.
    return min(np.pi * .98, 1.8 * size[0] / size[2])


def world_mesh(entity, frame, sections=24):
    state = entity['deformation']
    length, height, width = state['size']
    bend = state['bend_radians'][frame]
    fractions = np.linspace(-.5, .5, sections)
    angle = bend * fractions
    centers = axis_points(length, bend, fractions)
    normal = np.stack((-np.sin(angle), np.zeros_like(angle), np.cos(angle)), axis=-1)
    corners = np.array([[-1, 1], [1, 1], [1, -1], [-1, -1]])
    points = (centers[:, None] + corners[None, :, 0, None] * np.array([0, height/2, 0])
              + corners[None, :, 1, None] * width/2 * normal[:, None])
    pose = np.asarray(entity['entity_to_world'][frame])
    return points.reshape(-1, 3) @ pose[:3, :3].T + pose[:3, 3], faces(sections, 4)[:, ::-1]


def validate(state, frames):
    size = np.asarray(state['size'], float)
    bend = np.asarray(state['bend_radians'], float)
    if size.shape != (3,) or not np.isfinite(size).all() or (size <= 0).any():
        raise ValueError('Arc box needs three positive dimensions')
    if bend.shape != (frames,) or not np.isfinite(bend).all() or (np.abs(bend) > bend_limit(size)).any():
        raise ValueError('Arc box bend exceeds geometry bounds')
    if len(state.get('state_source', [])) != frames:
        raise ValueError('Arc box source timeline differs from scene')


def validate_hypothesis(spec, shown):
    if spec.get('plane') not in ('ground', 'view') or not spec.get('evidence') or not spec.get('expected_change'):
        raise ValueError('Arc box needs a bend plane, source evidence and an expected visual change')
    spline = spec.get('model', 'arc') == 'spline'
    if spec.get('model', 'arc') not in ('arc', 'spline'):
        raise ValueError('Unknown axis bend model')
    if spline:
        section = spec.get('section_width', 0)
        if not np.isfinite(section) or not 0 < section < 1:
            raise ValueError('Spline box requires a normalized projected section width')
        if 'section_ratio' in spec:
            ratio = np.asarray(spec['section_ratio'], float)
            if (ratio.shape != (2,) or not np.isfinite(ratio).all() or (ratio <= 0).any()
                    or not spec.get('section_evidence')):
                raise ValueError('Section ratio requires two positive dimensions and source evidence')
    ratio = np.asarray(spec.get('size_ratio', [1,1,1]), float)
    if not spline and ('size_ratio' not in spec or ratio.shape != (3,) or not np.isfinite(ratio).all() or (ratio <= 0).any()):
        raise ValueError('Arc box requires a positive length, height and width ratio')
    if spec.get('length_mode', 'variable') not in ('fixed', 'variable'):
        raise ValueError('Unknown axis length mode')
    landmarks = spec.get('landmarks', {})
    if landmarks and not spline:
        raise ValueError('Axis landmarks require a continuous sweep')
    for name, landmark in landmarks.items():
        span = landmark.get('span', [])
        station = landmark.get('station')
        if (not name or not landmark.get('evidence') or type(station) not in (float, int)
                or len(span) != 2 or not 0 <= span[0] <= station <= span[1] <= 1
                or span[0] == span[1]):
            raise ValueError('Axis landmarks require a named, represented region and source evidence')
    tracks = spec.get('track_keys', [])
    if tracks:
        if not spline:
            raise ValueError('Axis stations require a continuous sweep')
        track_frames = [key['frame'] for key in tracks]
        if track_frames != sorted(set(track_frames)):
            raise ValueError('Track keys must be unique and ordered')
        for key in tracks:
            frame = key['frame']
            names = key.get('landmarks')
            if names is not None and ('stations' in key or any(name not in landmarks for name in names)):
                raise ValueError('A source track must reference existing axis landmarks')
            stations = np.asarray(key['stations'] if names is None else
                                  [landmarks[name]['station'] for name in names], float)
            image = np.asarray(key['points'], float)
            if (type(frame) is not int or not 0 <= frame < len(shown) or not shown[frame]
                    or not key.get('evidence') or stations.ndim != 1 or not len(stations)
                    or image.shape != (len(stations), 2) or not np.isfinite(image).all()
                    or not np.isfinite(stations).all() or np.any(np.diff(stations) <= 0)
                    or stations[0] < 0 or stations[-1] > 1 or np.any((image < 0) | (image > 1))):
                raise ValueError('Track keys require ordered visible axis stations and image points')
    used = set()
    for name in ('keys', 'review_keys'):
        keys = spec.get(name, [])
        frames = [key['frame'] for key in keys]
        if not keys or frames != sorted(set(frames)) or used.intersection(frames):
            raise ValueError('Arc box fit and review keys must be ordered and distinct')
        used.update(frames)
        for key in keys:
            frame = key['frame']
            if type(frame) is not int or not 0 <= frame < len(shown) or not shown[frame] or not key.get('evidence'):
                raise ValueError('Arc box key requires visible source evidence')
            if spline and 'section_width' in key and not 0 < key['section_width'] < 1:
                raise ValueError('Source section width must be normalized to image width')
            coords = np.asarray(key['axis'], float)
            minimum = 4 if spline else 3
            if (coords.ndim != 2 or coords.shape[1] != 2 or len(coords) < minimum
                    or (not spline and len(coords) != 3)
                    or not np.isfinite(coords).all() or (coords < 0).any() or (coords > 1).any()
                    or (spline and np.any(np.linalg.norm(np.diff(coords, axis=0), axis=1) < 1e-8))):
                raise ValueError('Axis points must be normalized and ordered along the visible centerline')
            span = key.get('visible_span', [0., 1.])
            if len(span) != 2 or not 0 <= span[0] < span[1] <= 1:
                raise ValueError('Axis trace needs an ordered visible span')


def fit_entity(entity, spec, bundle, ground):
    """Fit sparse visible evidence, then interpolate only within visible spans."""
    n, h, w = bundle['depth'].shape
    poses = np.asarray(entity['entity_to_world']).copy()
    base_roots = poses[:, :3, 3].copy()
    shown = np.asarray(entity.get('exists', entity['renderable']), dtype=bool)
    size_ratio = np.asarray(spec['size_ratio'], float)
    pixels = np.array([key['axis'] for key in spec['keys']]) * [w, h] - .5
    frames = np.array([key['frame'] for key in spec['keys']])
    cameras = bundle['c2w']
    intrinsics = bundle['K']
    world_to_camera = np.linalg.inv(cameras)
    fractions = np.array([-.5, 0., .5])
    initial_size = np.linalg.norm(np.asarray(entity['parts'][0]['canonical_to_entity'])[:3, :3], axis=0)
    length0 = initial_size.max()
    ground = np.asarray(ground, float)
    ground /= np.linalg.norm(ground)

    bases = []
    for t, points in zip(frames, pixels):
        camera = cameras[t]
        side = ground if spec['plane'] == 'ground' else -camera[:3, 2]
        difference = np.r_[points[2]-points[0], 0.]
        axis = camera[:3, :3] @ (np.linalg.inv(intrinsics[t]) @ difference)
        axis -= side * (axis @ side)
        if np.linalg.norm(axis) < 1e-9:
            axis = np.cross(side, camera[:3, 1])
        axis /= max(np.linalg.norm(axis), 1e-9)
        bases.append(np.column_stack((axis, side, np.cross(axis, side))))
    bases = np.asarray(bases)
    scale = (length0 * size_ratio / size_ratio[0])
    limit = bend_limit(scale)
    key_centers = base_roots[frames]
    camera_depth = np.einsum('ij,ij->i', key_centers-cameras[frames, :3, 3], cameras[frames, :3, 2])
    depth_scale = max(float(np.median(np.abs(camera_depth))), length0)

    def decode(parameters):
        size = scale*np.exp(parameters[0])
        states = parameters[1:].reshape(-1, 5)
        rotation = bases @ Rotation.from_euler('y', states[:, 0]).as_matrix()
        roots = key_centers + states[:, 2:] * length0
        return size, states[:, 1], rotation, roots

    def loss(parameters):
        size, bends, rotations, roots = decode(parameters)
        axis = np.stack([axis_points(size[0], bend, fractions) for bend in bends])
        world = np.einsum('nij,npj->npi', rotations, axis) + roots[:, None]
        xyz = np.einsum('nij,npj->npi', world_to_camera[frames, :3, :3], world)
        xyz += world_to_camera[frames, None, :3, 3]
        pixel = np.einsum('nij,npj->npi', intrinsics[frames], xyz)
        projected = pixel[..., :2]/pixel[..., 2:].clip(depth_scale*.05)
        states = parameters[1:].reshape(-1, 5)
        return np.r_[((projected-pixels)/max(w,h)).ravel(),
                     (np.minimum(xyz[..., 2]/depth_scale-.05, 0)).ravel(),
                     .045*parameters[0], .014*states[:, 0], .005*bends, (.04*states[:, 2:]).ravel()]

    state_lo = [-1.50, -limit, -.7, -.7, -.7]
    state_hi = [1.50, limit, .7, .7, .7]
    fit = least_squares(loss, np.zeros(1+5*len(frames)),
                        bounds=(np.r_[-.8, np.tile(state_lo,len(frames))],
                                np.r_[.8, np.tile(state_hi,len(frames))]),
                        max_nfev=80, loss='soft_l1', f_scale=.02)
    size, key_bend, key_rotation, key_roots = decode(fit.x)
    bends = np.zeros(n)
    states = np.full(n, 'unseen', dtype=object)
    for span in visible_spans(shown):
        selected = (frames >= span.start) & (frames < span.stop)
        ids = frames[selected]
        states[span] = 'initial_straight'
        if not len(ids):
            continue
        timeline = np.arange(span.start, span.stop)
        clamped = np.clip(timeline, ids[0], ids[-1])
        delta = key_roots[selected] - base_roots[ids]
        poses[span, :3, 3] += np.column_stack([np.interp(clamped, ids, d) for d in delta.T])
        poses[span, :3, :3] = key_rotation[selected][0]
        bends[span] = key_bend[selected][0]
        if len(ids) > 1:
            poses[span, :3, :3] = Slerp(ids, Rotation.from_matrix(key_rotation[selected]))(clamped).as_matrix()
            bends[span] = PchipInterpolator(ids, key_bend[selected])(clamped)
        states[span] = 'held_key'
        states[ids[0]:ids[-1]+1] = 'interpolated'
        states[ids] = 'source_key'

    entity['entity_to_world'] = poses.tolist()
    entity['motion'] = 'deformable'
    entity['deformation'] = dict(schema=SCHEMA, size=size.tolist(), bend_radians=bends.tolist(),
                                 state_source=states.tolist())
    # A fitted arc has its own visible-span poses rather than an inherited trajectory spline.
    entity.pop('continuous_motion', None)


def render_review(scene, straight, report, bundle, path):
    from PIL import Image, ImageDraw
    from .geometry import scene_parts, mesh_preview

    _, h, w = bundle['depth'].shape
    width = 256
    height = round(h*width/w)
    scale = np.diag([width/w, height/h, 1.])
    scale[:2, 2] = (scale.diagonal()[:2]-1)/2
    keys_by_frame = {}
    for eid, item in report.items():
        for key in item['hypothesis']['review_keys']:
            keys_by_frame.setdefault(key['frame'], []).append((eid, key))
    board = Image.new('RGB', (width*3, len(keys_by_frame)*(height+22)), (28, 32, 38))
    for index, (frame, rows) in enumerate(sorted(keys_by_frame.items())):
        camera = bundle['c2w'][frame]
        intrinsics = scale @ bundle['K'][frame]
        rgb = Image.fromarray(np.uint8(np.clip(bundle['rgb'][frame]*255,0,255))).resize((width,height))
        draw = ImageDraw.Draw(rgb)
        for _, key in rows:
            points = np.asarray(key['axis'])*[width,height]-.5
            for x,y in points:
                draw.ellipse((x-2,y-2,x+2,y+2), fill=(255,219,60))
        top = index*(height+22)
        for column, (name, image) in enumerate([
            ('Source', rgb),
            ('Straight', Image.fromarray(mesh_preview(scene_parts(straight,frame),intrinsics,camera,width,height))),
            ('Fitted curve', Image.fromarray(mesh_preview(scene_parts(scene,frame),intrinsics,camera,width,height))),
        ]):
            board.paste(image, (column*width, top+22))
            ImageDraw.Draw(board).text((column*width+4,top+4), f'{name} f{frame}', fill='white')
    board.save(path)


def choose_spline(entity, spec, bundle, ground):
    """Use the same held-out, ordered source axis to compare both spline seeds."""
    from . import spline_box
    from .temporal_occupancy import project

    h, w = bundle['depth'].shape[1:]
    candidates, scores = {}, {}
    for plane in ('ground', 'view'):
        candidate = copy.deepcopy(entity)
        try:
            spline_box.fit_entity(candidate, dict(spec, plane=plane), bundle, ground)
        except ValueError:
            continue
        residuals = []
        for key in spec['review_keys']:
            t = key['frame']
            pose = np.asarray(candidate['entity_to_world'][t])
            target = spline_box.fit_curve(np.asarray(key['axis']))(np.linspace(0., 1., 24))
            visible = np.linspace(*key.get('visible_span', [0., 1.]), len(target))
            controls = np.asarray(candidate['deformation']['controls'][t])
            local = spline_box.fit_curve(controls)(visible)
            camera = {name: bundle[name][t:t+1] for name in ('K', 'c2w')}
            uv = project((local @ pose[:3, :3].T + pose[:3, 3])[None], camera)[0]
            residuals.extend(np.linalg.norm((uv + .5) / [w, h] - target, axis=1).tolist())
        if residuals and np.isfinite(residuals).all():
            candidates[plane] = candidate
            scores[plane] = float(np.median(residuals))
    if not candidates:
        raise ValueError('Neither spline plane produced a finite held-out projection')
    # An unconstrained plane should materially improve prediction, and a
    # separate source cue must support the added off-plane freedom.
    selected = 'ground' if 'ground' in candidates else 'view'
    if ('view' in candidates and spec.get('off_plane_evidence') and
            scores['view'] + max(.008, .15 * scores.get('ground', 0.)) < scores.get('ground', float('inf'))):
        selected = 'view'
    candidate = candidates[selected]
    candidate['initialization']['spline_selection'] = dict(
        plane=selected, held_out_median_image_error=scores,
        held_out_frames=[key['frame'] for key in spec['review_keys']],
        off_plane_evidence=spec.get('off_plane_evidence'))
    entity.update(candidate)
    return dict(spec, plane=selected)


def fit_scene(scene_path, spatial, output, *, initialize_only=False, report_only=False):
    from .scene import load_scene, validate_scene
    from . import spline_box
    from .temporal_occupancy import project
    scene, _, bundle = load_scene(scene_path)
    n, h, w = bundle['depth'].shape
    report = {}
    for entity in scene['entities']:
        hypothesis = spatial.get(entity['id'], {}).get('axis_bend')
        if hypothesis:
            if report_only:
                selection = entity['initialization'].get('spline_selection')
                if selection:
                    hypothesis = dict(hypothesis, plane=selection['plane'])
                report[entity['id']] = {'hypothesis': hypothesis, 'review_frames': [], 'plane_selection': selection}
                continue
            if (entity['motion'] != 'rigid' or len(entity['parts']) != 1
                    or entity['parts'][0]['kind'] != 'box'):
                raise ValueError('Axis bend needs one moving box as its initial occupancy')
            if hypothesis.get('model') == 'spline' and hypothesis.get('select_plane'):
                hypothesis = choose_spline(entity, hypothesis, bundle, scene['ground_normal'])
            else:
                fitter = spline_box.fit_entity if hypothesis.get('model') == 'spline' else fit_entity
                fitter(entity, hypothesis, bundle, scene['ground_normal'])
            report[entity['id']] = {'hypothesis': hypothesis, 'review_frames': []}
    if not report:
        return
    validate_scene(scene, n)
    if initialize_only:
        destination = new_run(output)
        write_json(destination/'scene.json', scene)
        return destination/'scene.json'
    straight = copy.deepcopy(scene)
    for entity in straight['entities']:
        if entity['id'] in report:
            state = entity['deformation']
            if state['schema'] == spline_box.SCHEMA:
                state.pop('route',None)
                state['controls'] = [spline_box.straight_controls(points).tolist() for points in state['controls']]
            else:
                state['bend_radians'] = [0.] * n
    by_id = {entity['id']: entity for entity in scene['entities']}
    straight_by_id = {entity['id']: entity for entity in straight['entities']}
    for eid, item in report.items():
        entity = by_id[eid]
        state = entity['deformation']
        for key in item['hypothesis']['review_keys']:
            t = key['frame']
            a = {name: bundle[name][t:t+1] for name in ('K','c2w')}
            pose = np.asarray(entity['entity_to_world'][t])
            target = np.asarray(key['axis']) * [w, h] - .5
            row = dict(frame=t, evidence=key['evidence'])
            for label, variant in [('fitted', state), ('straight', straight_by_id[eid]['deformation'])]:
                if state['schema'] == spline_box.SCHEMA:
                    local = spline_box.fit_curve(np.asarray(variant['controls'][t]))(np.linspace(0,1,200))
                else:
                    label = 'arc' if label == 'fitted' else label
                    local = axis_points(variant['size'][0], variant['bend_radians'][t], [-.5, 0., .5])
                uv = project((local @ pose[:3, :3].T + pose[:3, 3])[None], a)[0]
                row[label+'_axis_uv'] = ((uv+.5)/[w,h]).tolist()
                if state['schema'] == spline_box.SCHEMA:
                    distances = np.linalg.norm(uv[:, None] - target, axis=-1)
                    row[label+'_axis_error_px'] = float(distances.min(axis=0).mean())
                else:
                    row[label+'_axis_error_px'] = float(np.linalg.norm(uv-target, axis=1).mean())
            item['review_frames'].append(row)
    destination = new_run(output)
    write_json(destination/'scene.json', scene)
    write_json(destination/'straight.json', straight)
    render_review(scene, straight, report, bundle, destination/'contact.jpg')
    write_json(destination/'report.json', dict(base_scene=reference(scene_path), entities=report))
    return destination/'scene.json'
