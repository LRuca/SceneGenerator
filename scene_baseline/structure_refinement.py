"""Source-bound layout planes and oriented primitive assemblies.

The Agent declares image evidence and topology. This module estimates world
parameters; it neither chooses semantic structure nor accepts visual quality.
Source arrays/masks remain immutable. Background planes have separate evidence.
"""
import copy
import time
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .storage import read_json, reference, verify, write_json, new_run

SCHEMA = 'scene_baseline.structure_hypotheses.v1'


def validate(doc, geometry, source_video, shape, entity_ids):
    n, h, w = shape
    if doc.get('schema') != SCHEMA or doc.get('geometry') != geometry or doc.get('source_video') != reference(source_video):
        raise ValueError('Structure hypotheses must bind current source and geometry')
    if doc.get('coordinate_space') != 'normalized_image_edges' or doc.get('image_hw') != [h, w]:
        raise ValueError('Structure image coordinate contract')
    if not doc.get('reviewer') or not doc.get('analysis'):
        raise ValueError('Structure needs Agent analysis')
    camera = doc.get('camera', {})
    if camera.get('mode') not in ('fixed', 'estimated') or not camera.get('evidence'):
        raise ValueError('Camera mode needs whole-clip visual evidence')
    if camera['mode'] == 'fixed' and len(camera.get('static_regions', [])) < 1:
        raise ValueError('Fixed camera needs background regions for motion diagnostics')
    if 'vertical_edges' in camera:
        edges = camera['vertical_edges']
        if len(edges) < 2:
            raise ValueError('Vertical orientation needs two source lines')
        for edge in edges:
            uv = np.asarray(edge['uv'], float)
            if (type(edge['frame']) is not int or not 0 <= edge['frame'] < n or not edge.get('evidence')
                    or uv.shape != (2, 2) or not np.isfinite(uv).all()
                    or np.any((uv < 0) | (uv > 1)) or np.linalg.norm(uv[1]-uv[0]) < 1e-6):
                raise ValueError('Vertical line needs two distinct visible source points')
    names = []
    layout_names = {p['id'] for p in doc.get('layout', []) if p.get('mode', 'solid') == 'solid'}
    for plane in doc.get('layout', []):
        names.append(plane['id'])
        if plane['id'] in entity_ids or plane.get('role') not in ('ground', 'wall', 'ceiling', 'surface'):
            raise ValueError('Layout identity or plane role')
        if not plane.get('evidence') or not plane.get('regions'):
            raise ValueError('Layout needs visible source regions')
        mode = plane.get('mode', 'solid')
        if mode not in ('solid', 'perspective'):
            raise ValueError('Unknown layout mode')
        surface_model = plane.get('surface_model', 'plane')
        if plane.get('semantic_role', 'background') not in ('background', 'support'):
            raise ValueError('Layout style must be background or support')
        if surface_model not in ('plane', 'terrain', 'auto_ground'):
            raise ValueError('Unknown layout surface model')
        if surface_model == 'auto_ground' and plane['role'] != 'ground':
            raise ValueError('Automatic ground model selection requires a ground surface')
        if surface_model in ('terrain', 'auto_ground') and (
                plane['role'] not in ('ground', 'surface') or mode != 'solid'
                or any(plane.get(key) for key in ('components', 'openings', 'boundary_keys'))):
            raise ValueError('Terrain requires a solid ground or background surface with visible regions')
        if mode == 'perspective' and (plane.get('components') or plane.get('openings')):
            raise ValueError('Physical components and openings require a solid layout')
        if plane.get('detail_regions') and surface_model not in ('terrain', 'auto_ground'):
            raise ValueError('Local surface detail requires terrain')
        if plane.get('support_boundaries'):
            from .support_boundary import observations as boundary_observations
            marks = plane['support_boundaries']
            if (surface_model not in ('terrain', 'auto_ground')
                    or len(boundary_observations(marks, range(n))) != len(marks)):
                raise ValueError('Support boundary needs valid source polylines on terrain')
        for region in [*plane['regions'], *plane.get('detail_regions', [])]:
            polygon = np.asarray(region['polygon'], float)
            if type(region['frame']) is not int or not 0 <= region['frame'] < n or polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3 or not np.isfinite(polygon).all():
                raise ValueError('Invalid layout image polygon')
        if 'boundary_keys' in plane:
            if (plane['role'] != 'wall' and not plane.get('vertical')) or not plane.get('fit_boundary', True):
                raise ValueError('Boundary correspondences require a fitted vertical surface')
            if validate_corners(plane['boundary_keys'], n, face=True) < 4:
                raise ValueError('Vertical surface needs at least four boundary observations')
        if 'boundary_scope' in plane:
            if (plane['boundary_scope'] not in ('local', 'whole') or not plane.get('boundary_keys')
                    or (plane['boundary_scope'] == 'local' and not plane.get('bounds'))):
                raise ValueError('Boundary scope requires keys and local landmarks need separate surface bounds')
        frames = plane.get('review_frames', [])
        if frames != sorted(set(frames)) or any(type(t) is not int or not 0 <= t < n for t in frames):
            raise ValueError('Layout review frames must be ordered source frames')
        components = plane.get('components', [])
        component_ids = [part['id'] for part in components]
        if (components and plane['role'] != 'wall' or len(set(component_ids)) != len(component_ids)
                or any(not name or name.startswith('surface') for name in component_ids)):
            raise ValueError('Layout components need unique names on a wall')
        for part in components:
            center, size = np.asarray(part['center'], float), np.asarray(part['size'], float)
            if (center.shape != (3,) or size.shape != (3,) or not np.isfinite(np.r_[center, size]).all()
                    or np.any(size <= 0) or not part.get('evidence')):
                raise ValueError('Layout component needs finite extent and source evidence')
        for opening in plane.get('openings', []):
            names.append(opening['id'])
            validate_passage_views(opening, n, 4)
            if plane['role'] != 'wall':
                raise ValueError('An opening requires a wall plane')
    for gap in doc.get('ground_passages', []):
        names.append(gap['id'])
        validate_passage_views(gap, n, 2)
        if gap['ground'] not in {p['id'] for p in doc.get('layout', [])
                                 if p['role'] == 'ground' and p['id'] in layout_names and p.get('surface_model', 'plane') == 'plane'}:
            raise ValueError('A ground passage requires a fitted ground plane')
    shapes = doc.get('shapes', [])
    ids = [s['entity'] for s in shapes]
    background_ids = {s['entity'] for s in shapes if s.get('unsegmented_background') is True}
    if (len(set(names)) != len(names) or set(names) & (set(entity_ids) | background_ids)
            or len(set(ids)) != len(ids) or background_ids & set(entity_ids)
            or not set(ids) <= set(entity_ids) | background_ids):
        raise ValueError('Repeated or unknown structural entity')
    for spec in shapes:
        if not spec.get('evidence') or spec.get('orientation') != 'upright' or not spec.get('parts'):
            raise ValueError('Assembly needs evidence, upright orientation and parts')
        if 'depth_anchor' in spec:
            anchor = spec['depth_anchor']
            uv = np.asarray(anchor['uv'], float)
            if (spec['entity'] not in background_ids or spec.get('attachment')
                    or anchor.get('mode', 'plane') not in ('plane', 'scale_only')
                    or type(anchor['frame']) is not int or not 0 <= anchor['frame'] < n
                    or uv.shape != (2,) or not np.isfinite(uv).all()
                    or np.any((uv < 0) | (uv > 1))):
                raise ValueError('Background depth anchor needs a visible source point')
        if validate_corners(spec.get('keyframes', []), n) < 4:
            raise ValueError('Oriented shape needs at least four source corner observations')
        for part in spec['parts']:
            size, center = np.asarray(part['size'], float), np.asarray(part['center'], float)
            if part['kind'] not in ('box', 'plane', 'cylinder', 'sphere', 'cone') or size.shape != (3,) or center.shape != (3,) or not np.isfinite(np.r_[size, center]).all() or np.any(size <= 0):
                raise ValueError('Invalid dimensionless semantic part')
        if 'member_evidence' in spec:
            from .member_geometry import validate_members
            validate_members(spec, n)
            validate_members(spec, n, 'retained_member_evidence')
            if "member_inventory" in spec:
                inventory = spec["member_inventory"]
                if not isinstance(inventory, list):
                    raise ValueError("Member inventory must contain source tracks")
                validate_members(dict(member_evidence=inventory,
                                      parts=[dict(id=row["member"]) for row in inventory]), n)
        for ratio in spec.get('dimension_ratios', []):
            axes=ratio.get('axes', [])
            if len(axes)!=2 or any(type(v) is not int or v not in (0,1,2) for v in axes) or axes[0]==axes[1] or not np.isfinite(ratio.get('ratio',0)) or ratio.get('ratio',0)<=0 or not ratio.get('evidence'):
                raise ValueError('Dimension ratio needs distinct axes, positive ratio and Agent evidence')
        attachment=spec.get('attachment')
        if attachment and (attachment.get('layout') not in layout_names or not attachment.get('evidence')):
            raise ValueError('Surface attachment needs declared layout and Agent evidence')
    return doc


def validate_corners(keys, n, face=False):
    count = 0
    for key in keys:
        if type(key['frame']) is not int or not 0 <= key['frame'] < n or not key.get('evidence'):
            raise ValueError('Structure keyframe needs source evidence')
        for point in key.get('corners', []):
            uv, local = np.asarray(point['uv'], float), np.asarray(point['local'], float)
            if (uv.shape != (2,) or local.shape != (3,) or not np.isfinite(np.r_[uv, local]).all()
                    or np.any(np.abs(local) > .500001) or (face and local[2] != 0)):
                raise ValueError('Invalid source-to-structure correspondence')
            count += 1
        for edge in key.get('edges', []):
            uv = np.asarray(edge['uv'], float)
            local = np.asarray(edge['local'], float)
            if (not face or uv.shape != (2, 2) or local.shape != (2, 3)
                    or not np.isfinite(uv).all() or not np.isfinite(local).all()
                    or np.any((uv < 0) | (uv > 1)) or np.any(np.abs(local) > .500001)
                    or np.any(local[:, 2] != 0) or np.linalg.norm(uv[1]-uv[0]) < 1e-6
                    or np.linalg.norm(local[1]-local[0]) < 1e-6):
                raise ValueError('Vertical boundary edge needs a visible line segment and two local endpoints')
            count += 2
    return count


def validate_passage_views(spec, n, count):
    if not spec.get('evidence') or not spec.get('views'):
        raise ValueError('Passage requires source-frame boundary evidence')
    views = spec['views']
    for view in views:
        corners = view['uv']
        missing_lower = count == 4 and len(corners) == 4
        visible = [p for i,p in enumerate(corners) if not (missing_lower and i >= 2 and p is None)]
        points = np.asarray(visible, float)
        if (type(view['frame']) is not int or not 0 <= view['frame'] < n
                or len(corners) != count or points.shape != (len(visible),2) or not np.isfinite(points).all()):
            raise ValueError('Invalid passage image points')
    if count == 4 and not any(p is not None for view in views for p in view['uv'][2:]):
        raise ValueError('Wall opening needs an observed threshold corner')


def camera_arrays(a, model):
    """Apply a separately recorded camera model without mutating source geometry."""
    if model is None:
        return a
    if model.get('schema') != 'scene_baseline.camera_model.v1':
        raise ValueError('Unknown scene camera model')
    n = len(a['depth'])
    K, pose = np.asarray(model['K'], float), np.asarray(model['c2w'], float)
    if K.shape != (n, 3, 3) or pose.shape != (n, 4, 4) or not np.isfinite(K).all() or not np.isfinite(pose).all():
        raise ValueError('Invalid derived camera timeline')
    if not np.allclose(pose[:, 3], [0, 0, 0, 1]) or not np.allclose(pose[:, :3, :3].swapaxes(1, 2) @ pose[:, :3, :3], np.eye(3), atol=1e-5) or np.any(np.linalg.det(pose[:, :3, :3]) < .999):
        raise ValueError('Derived camera pose is not rigid')
    if np.any(K[:, [0, 1], [0, 1]] <= 0) or not np.allclose(K[:, 2], [0, 0, 1]):
        raise ValueError('Invalid derived camera calibration')
    return dict(a, K=K, c2w=pose)


def polygon_mask(polygon, h, w):
    from PIL import Image, ImageDraw
    image = Image.new('1', (w, h))
    ImageDraw.Draw(image).polygon([tuple(v) for v in np.asarray(polygon) * [w, h] - .5], fill=1)
    return np.asarray(image, bool)


def lift(uv, depth, a, t):
    ray = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(a['K'][t]).T
    return (ray * np.asarray(depth)[:, None]) @ a['c2w'][t, :3, :3].T + a['c2w'][t, :3, 3]


def project(points, a, t):
    cam = np.linalg.inv(a['c2w'][t])
    xyz = points @ cam[:3, :3].T + cam[:3, 3]
    pixel = xyz @ a['K'][t].T
    return pixel[:, :2] / np.maximum(xyz[:, 2:], 1e-8)


def passage_points(spec, a, center, normal):
    """Intersect ordered source edges with a shared fitted plane."""
    h, w = a['depth'].shape[1:]
    points = [[] for _ in spec['views'][0]['uv']]
    for view in spec['views']:
        t = view['frame']
        origin = a['c2w'][t, :3, 3]
        indices = [i for i,p in enumerate(view['uv']) if p is not None]
        uv = np.asarray([view['uv'][i] for i in indices])*[w,h]-.5
        rays = lift(uv, np.ones(len(indices)), a, t)-origin
        depth = ((center-origin)@normal)/(rays@normal)
        if not np.isfinite(depth).all() or (depth <= 0).any():
            raise ValueError('Passage rays must meet the fitted surface in front of the camera')
        for index,point in zip(indices, origin + rays*depth[:, None]):
            points[index].append(point)
    return np.array([np.median(values,axis=0) if values else [np.nan]*3 for values in points])


def passage_frame(spec, center, right, up, width, a, height=None):
    inward = np.cross(right, up)
    view = spec['views'][0]['frame']
    if (center-a['c2w'][view, :3, 3])@inward < 0:
        inward *= -1
    return dict(origin=center.tolist(), right=right.tolist(), up=up.tolist(),
                inward=inward.tolist(), width=float(width), height=height, evidence=spec['evidence'])


def cut_wall_openings(entity, specs, a, up):
    """Subtract rectangular voids from the fitted wall's solid coverage."""
    pose = np.asarray(entity['entity_to_world'][0])
    surface = np.asarray(entity['parts'][0]['canonical_to_entity'])
    center = (pose@surface)[:3, 3]
    # Use the actual surface axes, including a boundary fit if supplied.
    x, y, z = np.linalg.norm(surface[:3, :3], axis=0)/2
    solids = [(-x,-y,x,y)]
    passages = {}
    for spec in specs:
        local = (passage_points(spec, a, center, pose[:3,2])-center)@pose[:3,:3]
        left, right = np.sort([np.nanmean(local[[0,3],0]), np.nanmean(local[[1,2],0])])
        bottom, top = np.sort([local[:2,1].mean(), np.nanmean(local[2:,1])])
        if not (right > left and top > bottom):
            raise ValueError('Opening has no area on the fitted wall')
        updated = []
        for x0,y0,x1,y1 in solids:
            l,b,r,t = max(x0,left),max(y0,bottom),min(x1,right),min(y1,top)
            if r <= l or t <= b:
                updated.append((x0,y0,x1,y1))
            else:
                updated.extend((a0,b0,a1,b1) for a0,b0,a1,b1 in
                    [(x0,y0,l,y1),(r,y0,x1,y1),(l,y0,r,b),(l,t,r,y1)]
                    if a1>a0 and b1>b0)
        if updated == solids or not updated:
            raise ValueError('Opening must cut the fitted wall and retain surrounding surface')
        solids = updated
        right_axis = pose[:3,0]
        threshold = top if pose[:3,1]@up < 0 else bottom
        root = center + pose[:3,:3]@[(left+right)/2,threshold,0]
        passages[spec['id']] = passage_frame(spec, root, right_axis, up, right-left, a, float(top-bottom))
    parts = []
    for i,(x0,y0,x1,y1) in enumerate(solids):
        matrix = np.eye(4)
        matrix[:3,:3] = np.diag([x1-x0,y1-y0,2*z])
        matrix[:3,3] = surface[:3,3]+[(x0+x1)/2,(y0+y1)/2,0]
        parts.append(dict(entity['parts'][0], id=f'surface_{i}', canonical_to_entity=matrix.tolist()))
    entity['parts'] = parts
    return passages


def sample_depth(uv, a, t):
    h, w = a['depth'].shape[1:]
    values = []
    for x, y in np.rint(uv).astype(int):
        x, y = np.clip(x, 0, w-1), np.clip(y, 0, h-1)
        patch = a['depth'][t, max(0, y-2):min(h, y+3), max(0, x-2):min(w, x+3)]
        values.append(np.median(patch))
    return np.asarray(values)


def fit_plane(points, normal_hint=None, vertical_to=None, fixed_normal=None):
    """Trim predicted-depth outliers; diagnostics never decide acceptance."""
    points = np.asarray(points, float)
    keep = np.ones(len(points), bool)
    for _ in range(5):
        center = np.median(points[keep], axis=0)
        if fixed_normal is None:
            _, _, axes = np.linalg.svd(points[keep] - center, full_matrices=False)
            normal = axes[-1]
        else:
            normal = fixed_normal.copy()
        if vertical_to is not None:
            normal -= vertical_to * (normal @ vertical_to)
            normal /= np.linalg.norm(normal)
        residual = np.abs((points-center) @ normal)
        keep = residual <= np.quantile(residual, .8)
    if normal_hint is not None and normal @ normal_hint < 0:
        normal = -normal
    return center, normal, dict(points=len(points), median_distance=float(np.median(residual)), p90_distance=float(np.quantile(residual, .9)))


def background_motion(a, regions):
    """Measure image tracks in Agent-selected static regions; no quality gate."""
    import cv2
    n, h, w = a['depth'].shape
    gray = [cv2.cvtColor(np.clip(im*255, 0, 255).astype('uint8'), cv2.COLOR_RGB2GRAY) for im in a['rgb']]
    rows = []
    for region in regions:
        t0 = region.get('frame', 0)
        mask = polygon_mask(region['polygon'], h, w).astype('uint8')*255
        seeds = cv2.goodFeaturesToTrack(gray[t0], maxCorners=60, qualityLevel=.02, minDistance=6, mask=mask)
        if seeds is None:
            rows.append(dict(frame=t0, tracked=0));continue
        for t in sorted(set([0, n//2, n-1])):
            dest, good, _ = cv2.calcOpticalFlowPyrLK(gray[t0], gray[t], seeds, None)
            if dest is None:
                continue
            back, valid, _ = cv2.calcOpticalFlowPyrLK(gray[t], gray[t0], dest, None)
            if back is None:
                continue
            keep = good.ravel().astype(bool) & valid.ravel().astype(bool)
            keep &= np.linalg.norm(back[:, 0]-seeds[:, 0], axis=1) < 1.5
            flow = dest[keep, 0]-seeds[keep, 0]
            rows.append(dict(frame=t, tracked=int(keep.sum()), median_flow= np.median(flow, axis=0).tolist() if len(flow) else None))
    return rows


def prepare_camera(scene, a, spec, binding):
    result = copy.deepcopy(scene)
    motion = background_motion(a, spec.get('static_regions', []))
    report = dict(mode=spec['mode'], evidence=spec['evidence'], background_tracks=motion,
                  original_translation_range=np.ptp(a['c2w'][:, :3, 3], axis=0).tolist(), original_focal_range=float(np.ptp(a['K'][:, 0, 0])))
    if spec['mode'] == 'estimated':
        return result, a, report
    n = len(a['depth'])
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_matrix(a['c2w'][:, :3, :3]).mean().as_matrix()
    pose[:3, 3] = np.median(a['c2w'][:, :3, 3], axis=0)
    calibration = np.median(a['K'], axis=0)
    model = dict(schema='scene_baseline.camera_model.v1', mode='fixed', structure_hypotheses=binding,
                 evidence=spec['evidence'], K=np.repeat(calibration[None], n, 0).tolist(), c2w=np.repeat(pose[None], n, 0).tolist(),
                 method='Agent fixed-view hypothesis; shared median intrinsics and SO3 mean pose; original geometry retained')
    adjusted = camera_arrays(a, model)
    # Keep dynamic projections when removing predicted camera jitter. Structural
    # static entities are re-estimated below from shared image/depth evidence.
    for entity in result['entities']:
        roots = np.asarray(entity['entity_to_world'])
        if entity['motion'] != 'static':
            roots = adjusted['c2w'] @ np.linalg.inv(a['c2w']) @ roots
        else:
            root = roots[0]
            roots = (pose @ np.linalg.inv(a['c2w'][0]) @ root)[None]
        entity['entity_to_world'] = roots.tolist()
    result['camera_model'] = model
    return result, adjusted, report


def source_vertical(edges, a, up):
    h, w = a['depth'].shape[1:]
    normals = []
    for edge in edges:
        t = edge['frame']
        uv = np.asarray(edge['uv']) * [w, h] - .5
        rays = np.c_[uv, np.ones(2)] @ np.linalg.inv(a['K'][t]).T
        normal = a['c2w'][t, :3, :3] @ np.cross(*rays)
        normals.append(normal / np.linalg.norm(normal))
    _, singular, basis = np.linalg.svd(normals, full_matrices=True)
    vertical = basis[-1]
    if vertical @ up < 0:
        vertical = -vertical
    return vertical, dict(line_plane_rms=float(np.sqrt(np.mean((np.asarray(normals) @ vertical)**2))),
                          conditioning=float(singular[1]/singular[0]), edges=edges)


def plane_bounds(regions, a, center, basis):
    """Intersect the image coverage polygons with the current fitted plane."""
    _, h, w = a['depth'].shape
    normal = basis[:, 2]
    limit = np.median(a['depth'])*30
    extents = []
    for region in regions:
        t = region['frame']
        uv = np.asarray(region['polygon'])*[w, h]-.5
        camera = a['c2w'][t, :3, 3]
        rays = lift(uv, np.ones(len(uv)), a, t)-camera
        denominator = rays@normal
        depth = np.divide((center-camera)@normal, denominator,
                          out=np.full(len(rays), np.nan), where=np.abs(denominator)>1e-8)
        valid = np.isfinite(depth) & (depth>0) & (depth<limit)
        extents.extend((rays[valid]*depth[valid,None]+camera-center)@basis)
    return np.asarray(extents)


def ground_model(clouds, detail, up, scale):
    """Select a plane only when independently sampled views support it."""
    if detail or len(clouds) < 4:
        return dict(model='terrain', reason='detail_or_insufficient_coverage')
    held = clouds[1::3]
    train = np.concatenate([cloud for i, cloud in enumerate(clouds) if i%3 != 1])
    center, normal, _ = fit_plane(train, normal_hint=up)
    errors = [np.abs((cloud-center)@normal)/scale for cloud in held]
    worst_median = float(max(np.median(values) for values in errors))
    p80 = float(np.quantile(np.concatenate(errors), .80))
    planar = normal@up >= np.cos(np.deg2rad(12)) and worst_median <= .006 and p80 <= .02
    return dict(model='plane' if planar else 'terrain', held_out_worst_median=worst_median,
                held_out_p80=p80)


def layout_surface(spec, a, excluded, up, binding, vertical=None):
    n, h, w = a['depth'].shape
    points, detail, samples = [], [], []
    for regions, destination in ((spec['regions'], points), (spec.get('detail_regions', []), detail)):
        for region in regions:
            t = region['frame']
            mask = polygon_mask(region['polygon'], h, w) & ~excluded[t]
            yy, xx = np.nonzero(mask)
            if not len(xx):
                continue
            index = np.linspace(0, len(xx)-1, min(1600, len(xx))).round().astype(int)
            uv = np.c_[xx[index], yy[index]]
            cloud = lift(uv, a['depth'][t, yy[index], xx[index]], a, t)
            cloud = cloud[np.isfinite(cloud).all(axis=1)]
            if len(cloud) < 3:
                continue
            destination.append(cloud)
            samples.append(dict(frame=t, pixels=int(mask.sum()), detail=destination is detail))
    if not points:
        raise ValueError('No unoccluded layout evidence: '+spec['id'])
    role = spec['role']
    model = spec.get('surface_model', 'plane')
    selection = None
    boundaries = []
    if spec.get('support_boundaries'):
        from .support_boundary import fit_boundaries
        boundaries = fit_boundaries(spec['support_boundaries'], a, excluded)
    if model == 'auto_ground':
        selection = ground_model(points, detail or boundaries, up, max(float(np.median(a['depth'])), 1e-8))
        model = selection['model']
    if model == 'terrain':
        from .terrain import fit_mesh
        cloud = np.concatenate(points)
        detailed = np.concatenate(detail) if detail else None
        mesh_report = {}
        pose, vertices, faces = fit_mesh(cloud, up, a['c2w'][0, :3, 0], detail=detailed,
                                         boundaries=boundaries, report=mesh_report)
        entity = dict(id=spec['id'], label=spec.get('label', role), motion='static',
            parts=[dict(id='surface', kind='terrain', role=role, canonical_to_entity=np.eye(4).tolist(),
                        vertices=vertices.tolist(), faces=faces.tolist())],
            entity_to_world=[pose.tolist()], observed=[True]*n, renderable=[True]*n,
            fit_constraints=dict(lock_root=True, lock_yaw=True, lock_shape=True),
            semantic_style=dict(role=spec.get('semantic_role', 'background'), material=spec.get('material', 'neutral')),
            initialization=dict(representation='layout_terrain', structure_hypotheses=binding,
                                evidence=spec['evidence'], role=role))
        if mesh_report['boundary_vertices']:
            entity['parts'][0]['boundary_vertices'] = mesh_report['boundary_vertices']
        if detail:
            span = np.percentile(vertices[:, :2], 97, axis=0) - np.percentile(vertices[:, :2], 3, axis=0)
            entity['parts'][0]['support_radius'] = float(np.linalg.norm(span) / 15)
        boundary_report = [dict(id=row['id'], source_frame=row['frame'], heldout_frames=row['heldout_frames'],
                                trace_samples=len(row['points'])) for row in boundaries]
        return entity, up, dict(entity=spec['id'], role=role, surface_model='terrain',
                               regions=samples, vertices=len(vertices), triangles=len(faces),
                               height_span=float(np.ptp(vertices[:, 2])), model_selection=selection,
                               source_boundaries=boundary_report,
                               boundary_vertices=len(mesh_report['boundary_vertices']))
    center, normal, report = fit_plane(np.concatenate(points), normal_hint=up if role == 'ground' else None,
                                      vertical_to=up if role == 'wall' else None,
                                      fixed_normal=vertical if role == 'ground' else None)
    right = a['c2w'][0, :3, 0].copy()
    right -= normal*(right@normal);right /= np.linalg.norm(right)
    second = np.cross(normal, right)
    # Local XY span the surface; local Z is a thin slab. Positive determinant.
    basis = np.stack([right, second, normal], axis=1)
    extents = plane_bounds(spec.get('bounds', spec['regions']), a, center, basis)
    if len(extents) < 3:
        extents = (np.concatenate(points)-center)@basis
    lo, hi = extents[:, :2].min(0), extents[:, :2].max(0)
    span = np.maximum(hi-lo, np.median(a['depth'])*.001)
    thickness = np.median(a['depth'])*.001
    local_center = np.r_[(lo+hi)/2, 0.]
    # Ground visible face sits on fitted plane, solid thickness goes below it.
    if role == 'ground':
        local_center[2] -= thickness/2
    pose = np.eye(4);pose[:3,:3] = basis;pose[:3,3] = center+basis@local_center
    part = np.eye(4);part[:3,:3] = np.diag(np.r_[span, thickness])
    entity = dict(id=spec['id'], label=spec.get('label', role), motion='static',
                  parts=[dict(id='surface', kind='plane', role=role, canonical_to_entity=part.tolist())], entity_to_world=[pose.tolist()],
                  observed=[True]*n, renderable=[True]*n, fit_constraints=dict(lock_root=True, lock_yaw=True, lock_shape=True),
                  semantic_style=dict(role=spec.get('semantic_role', 'background'), material=spec.get('material','neutral')),
                  initialization=dict(representation='layout_surface', evidence_contract='source_regions_not_instance_masks',
                                      structure_hypotheses=binding, evidence=spec['evidence'], role=role))
    if (role == 'wall' or spec.get('vertical', False)) and spec.get('fit_boundary', True):
        # A large plane's depth normal alone does not preserve a wall/beam's
        # image boundary. Fit its rectangular face to separately declared edges.
        bounds=spec.get('bounds',spec['regions'])
        keys=spec.get('boundary_keys')
        face=[[-.5,.5,0],[.5,.5,0],[.5,-.5,0],[-.5,-.5,0]]
        if keys is None:
            keys=[]
            for region in bounds:
                if len(region['polygon'])!=4:
                    raise ValueError('Vertical layout boundary needs four ordered face corners')
                keys.append(dict(frame=region['frame'],evidence=spec['evidence'],corners=[dict(local=l,uv=v) for l,v in zip(face,region['polygon'])]))
        assembly=dict(entity=spec['id'],orientation='upright',evidence=spec['evidence'],keyframes=keys,
                      parts=[dict(id='surface',kind='plane',center=[0,0,0],size=[1,1,.1])])
        # Corners may lie on a foreground shelf or outside the crop. They
        # constrain projection, never provide the wall's depth measurements.
        fitted,face_report=fit_assembly(entity,assembly,a,up,binding,
                                       surface_points=np.concatenate(points),
                                       plane_seed=(center, normal) if 'boundary_keys' in spec else None)
        entity['parts']=fitted['parts'];entity['parts'][0]['role']=role
        entity['entity_to_world']=fitted['entity_to_world']
        report['boundary_fit']=face_report
        # Explicit coverage and local keys describe different observations.
        # Legacy keys without coverage still describe the full face.
        if 'boundary_keys' in spec and spec.get('bounds') and spec.get('boundary_scope','local') == 'local':
            pose = np.asarray(entity['entity_to_world'][0])
            extents = plane_bounds(bounds, a, pose[:3, 3], pose[:3, :3])
            if len(extents) < 3:
                extents = (np.concatenate(points)-pose[:3, 3])@pose[:3, :3]
                report['coverage_fallback'] = 'source_depth_regions'
            lo, hi = extents[:, :2].min(0), extents[:, :2].max(0)
            part = np.eye(4)
            part[:3, :3] = np.diag(np.r_[np.maximum(hi-lo, thickness), thickness])
            pose[:3, 3] += pose[:3, :2]@((lo+hi)/2)
            entity['parts'][0]['canonical_to_entity'] = part.tolist()
            entity['entity_to_world'] = [pose.tolist()]
            report['boundary_scope'] = 'local'
    actual_pose=np.asarray(entity['entity_to_world'][0])
    actual_normal=actual_pose[:3,2]
    if spec.get('review_frames'):
        transform = actual_pose @ np.asarray(entity['parts'][0]['canonical_to_entity'])
        face = np.array([[-.5, -.5, 0], [.5, -.5, 0], [.5, .5, 0], [-.5, .5, 0]])
        world = face @ transform[:3, :3].T + transform[:3, 3]
        report['projected_face_uv'] = [
            dict(frame=t, uv=((project(world, a, t) + .5) / [w, h]).tolist())
            for t in spec['review_frames']]
    report.update(entity=spec['id'], role=role, surface_model='plane', model_selection=selection,
                  normal=actual_normal.tolist(), center=actual_pose[:3,3].tolist(),
                  initial_depth_normal=normal.tolist(), initial_depth_center=center.tolist(), regions=samples,
                  extent_policy='ray intersections with fitted plane over declared whole-clip image bounds; rectangular plane envelope')
    return entity, normal, report


def fit_assembly(entity, spec, a, up, binding, surface_points=None, depth_plane=None, plane_seed=None, depth_gauge=None):
    n, h, w = a['depth'].shape
    if entity['motion'] != 'static':
        raise ValueError('Shared structural fitting currently needs a static entity; use root motion for dynamic occupancy')
    frames, local, pixels, points, line_indices, line_normals, line_tangents = [], [], [], [], [], [], []
    for key in spec['keyframes']:
        t = key['frame']
        corners = key.get('corners', [])
        uv = [v['uv'] for v in corners]
        local.extend(v['local'] for v in corners)
        for edge in key.get('edges', []):
            start = len(pixels) + len(uv)
            line_indices.extend([start, start+1])
            u, v = np.asarray(edge['uv']) * [w, h]
            tangent = v-u
            tangent /= np.linalg.norm(tangent)
            line_normals.extend([np.array([-tangent[1], tangent[0]])]*2)
            line_tangents.append(tangent)
            uv.extend(edge['uv'])
            local.extend(edge['local'])
        uv = np.asarray(uv)*[w, h]-.5
        pixels.extend(uv);frames.extend([t]*len(uv))
        depths=sample_depth(uv,a,t)
        if depth_plane is not None:
            plane_center,plane_normal=depth_plane
            rays=lift(uv,np.ones(len(uv)),a,t)-a['c2w'][t,:3,3]
            depths=((plane_center-a['c2w'][t,:3,3])@plane_normal)/(rays@plane_normal)
            if not np.isfinite(depths).all() or np.any(depths<=0):
                raise ValueError('Attached surface does not intersect source rays in front of camera')
        points.extend(lift(uv, depths, a, t))
    local, pixels, points, frames = np.asarray(local), np.asarray(pixels), np.asarray(points), np.asarray(frames)
    line_indices = np.asarray(line_indices, dtype=int)
    line_normals = np.asarray(line_normals).reshape(-1, 2)
    line_tangents = np.asarray(line_tangents).reshape(-1, 2)
    lower = pixels < -.5
    upper = pixels > np.array([w, h])-.5
    clipped = (lower | upper).any(axis=1)
    censored = spec.get('unsegmented_background') is True
    depth_rows = ~clipped if censored else np.ones(len(pixels), dtype=bool)
    seed_rows = depth_rows if depth_rows.any() else np.ones(len(pixels), dtype=bool)
    right = a['c2w'][0,:3,0].copy();right -= up*(right@up);right /= np.linalg.norm(right)
    base = np.stack([right, up, np.cross(right,up)],axis=1)
    seed_local = local[seed_rows]
    affine = np.linalg.lstsq(np.c_[seed_local,np.ones(len(seed_local))],points[seed_rows],rcond=None)[0]
    axis = affine[0]-up*(affine[0]@up)
    if np.linalg.norm(axis) < 1e-6:
        axis=right
    axis/=np.linalg.norm(axis)
    yaw = np.arctan2(-(base.T@axis)[2],(base.T@axis)[0])
    rotation = base@Rotation.from_euler('y',yaw).as_matrix()
    size = np.maximum(np.linalg.norm(affine[:3],axis=1),np.median(a['depth'])*.005)
    scale=float(np.median(a['depth']))
    ratios=spec.get('dimension_ratios',[])
    # A coordinate constant across all observed corners is indistinguishable
    # from a translation. Initialize its size from a declared ratio when the
    # other axis is observed, rather than treating the affine floor as evidence.
    observed_axes = np.ptp(seed_local, axis=0) > 1e-6
    initial_size = size.copy()
    for ratio in ratios:
        i, j = ratio['axes']
        if not observed_axes[i] and observed_axes[j]:
            initial_size[i] = size[j] * ratio['ratio']
        if observed_axes[i] and not observed_axes[j]:
            initial_size[j] = size[i] / ratio['ratio']
    center = np.median(points[seed_rows] - (seed_local * initial_size) @ rotation.T, axis=0)
    def decode(value):
        return value[:3]*scale,base@Rotation.from_euler('y',value[3]).as_matrix(),np.exp(value[4:])*scale
    def residual(value):
        c,R,s=decode(value);world=(local*s)@R.T+c
        predicted=np.empty_like(pixels)
        for t in np.unique(frames):
            gate=frames==t;predicted[gate]=project(world[gate],a,t)
        error = predicted-pixels
        if censored:
            # Once a corner is off-screen, its other pixel coordinate is
            # also unobserved. Only the violated image-edge bounds matter.
            error[clipped] = 0.
        if censored or depth_gauge is not None:
            error = np.where(lower, np.maximum(predicted+.5, 0), error)
            error = np.where(upper, np.minimum(predicted-(np.array([w, h])-.5), 0), error)
        signed = (error[line_indices]*line_normals).sum(1)
        error[line_indices] = signed[:, None] * line_normals
        terms=[(error/max(h,w)).ravel(),
               (value[4:]-np.log(initial_size/scale))*.006]
        if len(line_indices):
            # The source segment may be a cropped or partially occluded
            # subset of the physical edge. Require coverage along its line.
            fitted = (predicted[line_indices].reshape(-1, 2, 2)*line_tangents[:, None]).sum(2)
            observed = (pixels[line_indices].reshape(-1, 2, 2)*line_tangents[:, None]).sum(2)
            shortfall = np.c_[fitted.min(1)-observed[:, 0], observed[:, 1]-fitted.max(1)]
            terms.append(np.maximum(shortfall, 0).ravel()/max(h,w))
        if depth_gauge is not None:
            gauge_point, gauge_normal = depth_gauge
            terms.append(np.atleast_1d(.15*((c-gauge_point)@gauge_normal)/scale))
        elif surface_points is None:
            terms.append(((world[depth_rows]-points[depth_rows])/scale*(.5 if depth_plane is not None else .035)).ravel())
        else:
            # Region samples come only from source-positive background pixels.
            # Point-to-plane anchors preserve the shared world-depth gauge;
            # unlike corner-depth lifting, they cannot copy a foreground edge.
            signed=(surface_points-c)@R[:,2]/scale
            terms.append(signed*.5/np.sqrt(len(signed)/len(points)))
        for ratio in ratios:
            i,j=ratio['axes']
            weight = .025 if depth_gauge is not None else .1
            terms.append(np.atleast_1d((value[4+i]-value[4+j]-np.log(ratio['ratio']))*weight))
        if plane_seed is not None:
            depths = ((world - a['c2w'][frames, :3, 3]) * a['c2w'][frames, :3, 2]).sum(1)
            terms.append(np.minimum(depths/scale-.03, 0))
        return np.concatenate(terms)
    initial=np.r_[center/scale,yaw,np.log(initial_size/scale)]
    if depth_gauge is not None:
        low = np.r_[initial[:3]-1.5, yaw-np.pi*.49, initial[4:]-2.]
        high = np.r_[initial[:3]+1.5, yaw+np.pi*.49, initial[4:]+2.]
        seeds = [initial + np.r_[np.zeros(3), offset, np.zeros(3)] for offset in (0., -.9, .9)]
        solved = min((least_squares(residual, seed, bounds=(low, high), max_nfev=150,
                                    loss='soft_l1', f_scale=.01) for seed in seeds), key=lambda result: result.cost)
    elif plane_seed is None:
        solved=least_squares(residual,initial,max_nfev=150,loss='soft_l1',f_scale=.01)
    else:
        # Boundary landmarks often lie on occlusion edges or outside the crop.
        # Seed from positive region depth and several upright headings instead
        # of treating the boundary pixels' depths as a fitted world rectangle.
        seed_center, seed_normal = plane_seed
        region_depth = np.median(np.linalg.norm(surface_points - a['c2w'][0,:3,3], axis=1))
        focal = np.median(a['K'][:, 0, 0])
        initial_size = np.r_[np.maximum(np.ptp(pixels, axis=0) * region_depth / focal, scale*.01), scale*.005]
        normal = base.T @ seed_normal
        depth_yaw = np.arctan2(normal[0], normal[2])
        depth_yaw = (depth_yaw+np.pi/2) % np.pi - np.pi/2
        seeds = [np.r_[seed_center/scale, angle, np.log(initial_size/scale)]
                 for angle in (depth_yaw, -.65, 0., .65)]
        low = np.r_[[-np.inf]*4, np.log(initial_size/scale)-2.]
        high = np.r_[[np.inf]*4, np.log(initial_size/scale)+2.]
        solved = min((least_squares(residual, seed, bounds=(low, high), max_nfev=85,
                                    loss='soft_l1', f_scale=.01) for seed in seeds), key=lambda result: result.cost)
    c,R,size=decode(solved.x);pose=np.eye(4);pose[:3,:3]=R;pose[:3,3]=c
    parts=[]
    for part in spec['parts']:
        matrix=np.eye(4)
        rotation=Rotation.from_euler('xyz',part.get('rotation_deg',[0,0,0]),degrees=True).as_matrix()
        matrix[:3,:3]=rotation@np.diag(np.asarray(part['size'])*size)
        matrix[:3,3]=np.asarray(part['center'])*size
        parts.append(dict(id=part['id'],kind=part['kind'],canonical_to_entity=matrix.tolist()))
    updated=copy.deepcopy(entity)
    updated.update(parts=parts,entity_to_world=[pose.tolist()],fit_constraints=dict(lock_root=True,lock_yaw=True,lock_shape=True))
    updated.pop('component_observations',None)
    updated['initialization']=dict(updated['initialization'],representation='oriented_assembly',
        structure_hypotheses=binding,structure_evidence=spec['evidence'],
        geometry_policy='shared upright rotation and dimensions from source image corners plus weak depth; dimensionless Agent topology',
        whole_occupancy_policy='previous full box retained as evidence only; rendered parts now express surface/void topology')
    # Old complete-box feedback remains inspectable but cannot describe a hollow
    # assembly as if each part were the original full occupancy.
    updated['initialization'].pop('temporal_occupancy',None)
    error=residual(solved.x)[:len(pixels)*2].reshape(-1,2)*max(h,w)
    point_rows = np.ones(len(pixels), dtype=bool)
    point_rows[line_indices] = False
    report=dict(entity=entity['id'], parts=len(parts),world_size=size.tolist(),yaw_radians=float(solved.x[3]),
                corner_rms_px=float(np.sqrt(np.mean(error**2))),corner_observations=len(pixels),evaluations=solved.nfev,
                corner_pixels=pixels.tolist(),corner_frames=frames.tolist(),corner_local=local.tolist(),
                censored_corners=int(clipped.sum()) if censored else 0,
                depth_anchor='attached_layout_surface' if depth_plane is not None else ('unoccluded_source_region_plane' if surface_points is not None else 'weak_corner_depth'),
                attachment=spec.get('attachment'),
                dimension_ratios=ratios,axes_without_corner_span=np.flatnonzero(~observed_axes).tolist(),
                evidence_status='Agent corner estimates; source depth approximate and hidden thickness unverified',automatic_acceptance=False)
    if len(line_indices):
        report.update(edge_observations=len(line_indices)//2,
                      edge_rms_px=float(np.sqrt(np.mean(np.sum(error[line_indices]**2, axis=1)))),
                      corner_observations=int(point_rows.sum()),
                      corner_rms_px=float(np.sqrt(np.mean(error[point_rows]**2))) if point_rows.any() else None)
    return updated,report


def fit_depth_anchored_assembly(entity, spec, a, up, binding, anchor):
    """A single depth sample can fix scale without placing all corners on its plane."""
    choices = {'depth_plane': {'depth_plane': anchor}, 'scale_only': {'depth_gauge': anchor}}
    keys = sorted(spec['keyframes'], key=lambda key: key['frame'])
    _, h, w = a['depth'].shape
    image_wh = np.array([w, h])
    visible = {key['frame']: [p for p in key['corners'] if all(0 <= uv <= 1 for uv in p['uv'])]
               for key in keys}
    depth_coordinates = {p['local'][2] for points in visible.values() for p in points}
    usable = [t for t, points in visible.items() if len(points) >= 3]
    selected = 'depth_plane'
    scores = {}
    if len(usable) >= 3 and len(depth_coordinates) > 1:
        folds = [usable[i::3] for i in range(3)]
        for name, options in choices.items():
            error = []
            for held in folds:
                train = [key for key in keys if key['frame'] not in held]
                fitted, report = fit_assembly(entity, dict(spec, keyframes=train), a, up, binding, **options)
                pose = np.asarray(fitted['entity_to_world'][0])
                for t in held:
                    points = visible[t]
                    local = np.asarray([p['local'] for p in points]) * report['world_size']
                    pixel = np.asarray([p['uv'] for p in points]) * image_wh - .5
                    projected = project(local @ pose[:3, :3].T + pose[:3, 3], a, t)
                    error.extend(np.linalg.norm(projected - pixel, axis=1))
            scores[name] = np.quantile(error, [.5, .75, .9])
        plane, scale = scores['depth_plane'], scores['scale_only']
        tolerance = max(1., .003 * max(image_wh))
        if np.all(scale[:2] + tolerance <= plane[:2]) and scale[2] <= plane[2] + max(tolerance, .05 * plane[2]):
            selected = 'scale_only'
    fitted, report = fit_assembly(entity, spec, a, up, binding, **choices[selected])
    report['depth_anchor_selection'] = dict(selected=selected, quantiles=[.5, .75, .9],
                                           held_out_px={k: v.tolist() for k, v in scores.items()},
                                           held_out_frames=usable if scores else [])
    return fitted, report


def refine(scene_path, hypothesis_path, source_video, out):
    from .scene import load_scene,validate_scene
    scene,_,original=load_scene(scene_path)
    n,h,w=original['depth'].shape
    doc=validate(read_json(hypothesis_path),scene['geometry_manifest'],source_video,(n,h,w),{e['id'] for e in scene['entities']})
    binding=reference(hypothesis_path)
    start=time.monotonic();p=new_run(out)
    scene,a,camera_report=prepare_camera(scene,original,doc['camera'],binding)
    with np.load(verify(read_json(verify(scene['masks_manifest']))['data'])) as z:
        masks=z['masks']
        excluded=masks.any(axis=0)
        mask_index={eid: i for i, eid in enumerate(z['ids'].tolist())}
    initial_up=np.asarray(scene['ground_normal'])
    vertical = None
    if doc['camera'].get('vertical_edges'):
        vertical, camera_report['source_vertical'] = source_vertical(doc['camera']['vertical_edges'], a, initial_up)
    up=initial_up if vertical is None else vertical
    scene['ground_normal']=up.tolist()
    layouts=[];plane_reports=[];passages={};perspective=[]
    ordered = sorted(doc.get('layout', []), key=lambda spec: spec['role'] != 'ground')
    solids = [spec for spec in ordered if spec.get('mode', 'solid') == 'solid']
    # Ground supplies a common vertical; walls may be constrained perpendicular.
    for spec in solids:
        entity,normal,report=layout_surface(spec,a,excluded,up,binding,vertical=vertical)
        if spec['role']=='ground' and spec.get('surface_model', 'plane') == 'plane':
            up=normal;scene['ground_normal']=up.tolist()
        layouts.append(entity);plane_reports.append(report)
    for spec in ordered:
        if spec.get('mode') != 'perspective':
            continue
        entity, _, report = layout_surface(spec, a, excluded, up, binding, vertical=vertical)
        pose = np.asarray(entity['entity_to_world'][0]) @ np.asarray(entity['parts'][0]['canonical_to_entity'])
        corners = np.array([[-.5,.5,0],[.5,.5,0],[.5,-.5,0],[-.5,-.5,0]])
        world = corners @ pose[:3, :3].T + pose[:3, 3]
        perspective.append(dict(id=spec['id'], outline=world.tolist(), evidence=spec['evidence']))
        plane_reports.append(dict(report, mode='perspective'))
    for spec, entity in zip(solids, layouts):
        surface = np.asarray(entity['parts'][0]['canonical_to_entity'])
        if spec.get('openings'):
            passages.update(cut_wall_openings(entity, spec['openings'], a, up))
        if spec.get('components'):
            width, height = np.linalg.norm(surface[:3, :2], axis=0)
            units = np.array([width, height, min(width, height)])
            pose = np.asarray(entity['entity_to_world'][0])
            sign = np.sign(pose[:3, 2] @ (a['c2w'][0,:3,3]-pose[:3, 3]))
            for part in spec['components']:
                matrix = np.eye(4)
                matrix[:3, :3] = np.diag(part['size'] * units)
                matrix[:3, 3] = surface[:3, 3] + part['center'] * units * [1, 1, sign]
                entity['parts'].append(dict(id=part['id'], kind='box', role='wall',
                                            canonical_to_entity=matrix.tolist()))
    by_layout = {entity['id']: entity for entity in layouts}
    for gap in doc.get('ground_passages', []):
        ground = by_layout[gap['ground']]
        transform = np.asarray(ground['entity_to_world'][0])@np.asarray(ground['parts'][0]['canonical_to_entity'])
        center = transform[:3,3]+transform[:3,2]/2
        normal = transform[:3,2]/np.linalg.norm(transform[:3,2])
        left,right = passage_points(gap, a, center, normal)
        width = np.linalg.norm(right-left)
        if width <= 1e-8:
            raise ValueError('Ground passage endpoints must be distinct')
        passages[gap['id']] = passage_frame(gap, (left+right)/2, (right-left)/width, normal, width, a)
    refitted=[]
    if a is not original or not np.allclose(up, initial_up):
        from .initialize_v21 import fit_spatial_human
        spatial = {}
        for entity in scene['entities']:
            note = entity['initialization']
            facing = note.get('facing', {})
            if facing.get('status') not in ('source_hypothesis', 'unresolved'):
                continue
            binding_path = note['spatial_hypotheses']['path']
            if binding_path not in spatial:
                spatial[binding_path] = {e['id']: e for e in read_json(verify(note['spatial_hypotheses']))['entities']}
            eid = entity['id']
            spec = dict(spatial[binding_path][eid], facing=facing)
            poses, parts, deformation, lift_report, direction = fit_spatial_human(
                spec, note['temporal_occupancy'], a,
                masks[mask_index[eid]] & np.asarray(entity['renderable'])[:, None, None], up)
            entity.update(entity_to_world=poses.tolist(), parts=parts, deformation=deformation)
            note.update(spatial_lift=lift_report, facing=direction)
            refitted.append(eid)
    replacements={};shape_reports=[];entities={e['id']:e for e in scene['entities']}
    for spec in doc.get('shapes',[]):
        depth_plane=None
        depth_gauge=None
        if spec.get('attachment'):
            support=next(e for e in layouts if e['id']==spec['attachment']['layout'])
            if support['parts'][0]['kind'] == 'terrain':
                raise ValueError('Planar structural attachments require a planar layout')
            pose=np.asarray(support['entity_to_world'][0]);normal=pose[:3,2].copy()
            if normal@(a['c2w'][0,:3,3]-pose[:3,3])<0:normal=-normal
            thickness=np.linalg.norm(np.asarray(support['parts'][0]['canonical_to_entity'])[:3,2])
            # Put the attached visible face on the camera-facing surface;
            # a shared scale-relative numerical clearance avoids coplanar slabs.
            depth_plane=(pose[:3,3]+normal*(thickness/2+np.median(a['depth'])*.001),normal)
        elif 'depth_anchor' in spec:
            anchor = spec['depth_anchor']
            frame = anchor['frame']
            uv = np.asarray([anchor['uv']])*[w,h]-.5
            point = lift(uv, sample_depth(uv,a,frame), a, frame)[0]
            anchor_direction = a['c2w'][frame,:3,2]
            if anchor.get('mode') == 'scale_only':
                depth_gauge = (point, anchor_direction)
            else:
                depth_plane = (point, anchor_direction)
        eid = spec['entity']
        entity = entities.get(eid)
        if entity is None:
            entity = dict(id=eid, label=spec.get('label', eid), motion='static',
                          observed=[False]*n, renderable=[True]*n, initialization={},
                          semantic_style=dict(role='background', material=spec.get('material','neutral')))
        test_depth = (depth_plane is not None and 'depth_anchor' in spec and not spec.get('attachment')
                      and spec.get('unsegmented_background') and len(spec['parts']) == 1
                      and spec['parts'][0]['kind'] == 'box')
        if test_depth:
            fitted, report = fit_depth_anchored_assembly(entity, spec, a, up, binding, depth_plane)
        else:
            fitted, report = fit_assembly(entity, spec, a, up, binding, depth_plane=depth_plane,
                                          depth_gauge=depth_gauge)
        if 'depth_anchor' in spec:
            used_gauge = depth_gauge is not None or report.get('depth_anchor_selection', {}).get('selected') == 'scale_only'
            report['depth_anchor'] = dict(kind='shared_scale_depth' if used_gauge else 'source_point_camera_depth',
                                          **spec['depth_anchor'])
        replacements[eid] = fitted
        shape_reports.append(report)
    scene['entities']=[replacements.pop(e['id'],e) for e in scene['entities']]+layouts+list(replacements.values())
    if perspective:
        scene['perspective_references'] = perspective
    if passages:
        scene['passages'] = passages
    scene['structure_hypotheses']=binding
    scene['stage']='source_bound_structure_candidate_requires_agent_review'
    scene['limitations']+=['Layout planes and declared openings from sparse source evidence and predicted depth are approximate.',
                           'Structural part proportions and image corners are Agent hypotheses, not measured hidden truth.']
    validate_scene(scene,n);write_json(p/'scene.json',scene)
    report=dict(schema='scene_baseline.structure_report.v1',input_scene=reference(scene_path),hypotheses=binding,
                source_video=reference(source_video),producer=reference(__file__),camera=camera_report,
                layout=plane_reports,assemblies=shape_reports,facing_refitted=refitted,passages=passages,
                seconds=time.monotonic()-start,automatic_acceptance=False,
                source_arrays_modified=False,synthetic_masks_created=False)
    write_json(p/'report.json',report)
    return p/'scene.json'


def feedback(scene_path, report_path, out):
    """Draw hypothesis/reprojection only in the Agent review, never control media."""
    from PIL import Image, ImageDraw
    from .scene import load_scene
    import imageio.v2 as iio
    scene,_,a=load_scene(scene_path);report=read_json(report_path)
    p=new_run(out);frames=[];n,h,w=a['depth'].shape
    entities={e['id']:e for e in scene['entities']}
    for t in range(n):
        image=Image.fromarray(np.clip(a['rgb'][t]*255,0,255).astype('uint8'))
        draw=ImageDraw.Draw(image)
        for item in report['assemblies']:
            entity=entities[item['entity']];root=np.asarray(entity['entity_to_world'])[0]
            size = entity['initialization'].get('visibility_refit_size', item['world_size'])
            local = np.asarray(item['corner_local']) * size
            uv=project(local@root[:3,:3].T+root[:3,3],a,t)
            gate=np.asarray(item['corner_frames'])==t
            for point in uv:
                x,y=point;draw.ellipse((x-3,y-3,x+3,y+3),outline=(255,80,70),width=2)
            for point in np.asarray(item['corner_pixels'])[gate]:
                x,y=point;draw.ellipse((x-5,y-5,x+5,y+5),outline=(20,230,240),width=2)
        frames.append(np.asarray(image))
    iio.mimwrite(p/'overlay.mp4',frames,fps=1/np.median(np.diff(a['times_s'])),codec='libx264',macro_block_size=1)
    picks=np.unique(np.linspace(0,n-1,7).round().astype(int))
    Image.fromarray(np.concatenate([frames[t] for t in picks])).save(p/'contact.jpg')
    write_json(p/'feedback.json',dict(scene=reference(scene_path),report=reference(report_path),
        meaning='Cyan: Agent source-corner hypothesis at declared frame. Red: final shared structural reprojection. Neither is hidden truth.',
        conditioning_media=False,automatic_acceptance=False))
