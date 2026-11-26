"""Prompt-aware Agent relations and a bounded group solve preserving whole occupancy.

No VLM calls or quality verdicts. Source-positive rays are fixed observations;
semantic events without represented geometry remain text for the next generator.
"""
import argparse
import copy
import time
import numpy as np
import torch
from . import passage_events, route_corridor
from .storage import read_json, reference, verify, write_json, new_run

SCHEMA = 'scene_baseline.interaction_hypotheses.v1'
CONTACT_IMAGE_TOLERANCE = .03

KINDS = {'visible', 'above', 'occludes', 'supported_by', 'traverses', 'in_front_of', 'semantic'}


def visible_owner_residual(owner_alpha, owner_depth, layers, evidence, scale):
    """Combine lost coverage and the most opaque nearer entity on each source ray."""
    owner_hit = torch.isfinite(owner_depth)
    nearest = torch.full_like(owner_depth, torch.inf)
    blocker = torch.zeros_like(owner_alpha)
    owner = torch.where(owner_hit, owner_depth, 0.)
    for alpha, depth in layers:
        hit = torch.isfinite(depth)
        other = torch.where(hit, depth, 0.)
        # Broad enough to supply gradients on both sides of a contact.
        front = torch.sigmoid((owner-other)/(scale*.02))
        blocker = torch.maximum(blocker, alpha*front*(hit & owner_hit))
        nearest = torch.minimum(nearest, depth)
    # Near the silhouette use the soft approximation for the gradient. For a
    # definite miss or a covered ray, keep the same ownership as the renderer.
    soft_visible = owner_alpha*(1-blocker)
    hard_visible = (owner_hit & (owner_depth <= nearest)).to(owner_alpha.dtype)
    error = 1-soft_visible
    exact = (1-hard_visible)
    surrogate = error.square()
    raster_loss = ((exact + (surrogate-surrogate.detach()))*evidence).sum()/evidence.sum().clamp_min(1)
    return raster_loss, nearest


def validate(document, recipe_path, source_video, geometry, entity_ids, n, passage_ids=(), wall_ids=()):
    if document.get('schema') != SCHEMA:
        raise ValueError('Unknown interaction hypothesis schema')
    for name, path in [('recipe', recipe_path), ('source_video', source_video), ('geometry', geometry)]:
        if document.get(name) != reference(path):
            raise ValueError('Interaction hypotheses have another ' + name)
    if not document.get('reviewer') or not document.get('analysis'):
        raise ValueError('Agent review and analysis required')
    recipe = read_json(recipe_path)
    claims = document.get('prompt_assessment', [])
    if not claims:
        raise ValueError('Assess original prompt before geometric correction')
    for claim in claims:
        if (not claim.get('quote') or claim['quote'] not in recipe['source_prompt'] or
            claim.get('status') not in ('supported', 'contradicted', 'unknown') or not claim.get('evidence')):
            raise ValueError('Prompt claim must quote the original and record evidence/status')
    members = set()
    groups = document.get('groups', [])
    if not groups:
        raise ValueError('No Agent interaction group')
    for group in groups:
        if not group.get('evidence') or not group.get('members'):
            raise ValueError('Group evidence and members required')
        for member in group['members']:
            eid = member['entity']
            if eid not in entity_ids or eid in members:
                raise ValueError('Unknown or repeated interaction entity')
            members.add(eid)
            if not set(member.get('adjust', [])) <= {'root', 'box_extent', 'shared_scale', 'axis_shape', 'section_size', 'tilt'}:
                raise ValueError('Unsupported group degree of freedom')
            if 'shared_scale' in member.get('adjust', []) and (
                    'root' not in member['adjust'] or not member.get('scale_evidence')):
                raise ValueError('Shared scale adjustment needs root freedom and source evidence')
        phases = group.get('phases', [])
        if not phases:
            raise ValueError('Group needs observed phases')
        for phase in phases:
            start, end = phase['frames']
            if any(type(t) is not int for t in (start, end)) or not 0 <= start <= end < n or not phase.get('evidence'):
                raise ValueError('Invalid observed phase')
            passage_events.validate([event for _, event in passage_events.observed_events(phase)], start, end,
                                    {m['entity']:m.get('adjust', []) for m in group['members']}, entity_ids)
            for rel in phase.get('relations', []):
                if rel.get('kind') not in KINDS or rel.get('basis') not in ('observed', 'inferred', 'prompt_only') or not rel.get('evidence'):
                    raise ValueError('Relation kind, basis and evidence required')
                if rel['kind'] != 'semantic' and rel['basis'] == 'prompt_only':
                    raise ValueError('Prompt-only desired relations cannot override source geometry')
                if rel.get('subject') not in {m['entity'] for m in group['members']}:
                    raise ValueError('Relation subject outside group')
                if rel['kind'] in ('above', 'occludes', 'supported_by') and (rel.get('object') not in entity_ids or rel['object'] == rel['subject']):
                    raise ValueError('Relation object invalid')
                if rel['kind'] == 'in_front_of':
                    adjust = next(m.get('adjust', []) for m in group['members'] if m['entity'] == rel['subject'])
                    if rel.get('object') not in wall_ids or 'root' not in adjust or rel['basis'] != 'observed':
                        raise ValueError('Foreground relation needs observed evidence, an adjustable subject and a modeled wall')
                if rel['kind'] == 'supported_by':
                    scope = rel.get('contact_scope', 'phase')
                    if scope not in ('phase', 'evidence_frames') or (scope == 'evidence_frames' and rel['basis'] != 'observed'):
                        raise ValueError('Frame-specific support requires observed contact')
                    if rel.get('tangent_motion', 'free') not in ('free', 'follow'):
                        raise ValueError('Support tangent motion must be free or follow')
                    anchors = np.asarray(rel.get('subject_anchors', [rel.get('subject_anchor')]), dtype=float)
                    if (anchors.ndim != 2 or anchors.shape[1:] != (3,) or len(anchors) not in (1, 2, 4)
                        or not np.isfinite(anchors).all() or np.any(np.abs(anchors) > .5)
                        or len(np.unique(anchors, axis=0)) != len(anchors)
                        or ('subject_anchors' in rel and ('subject_anchor' in rel or len(anchors) == 1))
                        or not rel.get('subject_part') or not rel.get('object_part')):
                        raise ValueError('Support requires a local point, edge or face and named parts')
                    if 'contact_patch' in rel:
                        patch = np.asarray(rel['contact_patch'], float)
                        if (patch.shape != (2,) or not np.isfinite(patch).all()
                                or np.any((patch <= 0.) | (patch > .5))
                                or len(anchors) != 1 or not np.allclose(anchors[0], [0., -.5, 0.])
                                or not rel.get('source_contacts')):
                            raise ValueError('A source contact patch requires bounded lower-face dimensions')
                    if len(anchors) == 4:
                        fixed = np.ptp(anchors, axis=0) == 0
                        if fixed.sum() != 1 or abs(anchors[0, fixed][0]) != .5 or np.any(abs(anchors) != .5):
                            raise ValueError('Face support needs the four corners of one box face')
                if rel['kind'] == 'traverses':
                    if rel.get('object') not in passage_ids or 'root' not in next(
                            m.get('adjust', []) for m in group['members'] if m['entity'] == rel['subject']):
                        raise ValueError('Traversal requires a modeled passage and an adjustable subject')
                    keys = rel.get('keys', [])
                    frames = [k['frame'] for k in keys]
                    distances = np.asarray([k['distance'] for k in keys], float)
                    if (len(frames) < 3 or frames != sorted(set(frames))
                            or any(type(t) is not int or not start <= t <= end for t in frames)
                            or not np.isfinite(distances).all()
                            or not (distances[0] < 0 < distances[-1]) or not (distances == 0).any()
                            or (np.diff(distances) < 0).any()):
                        raise ValueError('Traversal keys must progress from approach through the opening to the far side')
                evidence = rel.get('evidence_frames', [])
                if not evidence or any(type(t) is not int or not start <= t <= end for t in evidence):
                    raise ValueError('Relation needs phase-local visual evidence frames')
                if 'source_contacts' in rel:
                    samples = rel['source_contacts']
                    if (rel['kind'] != 'supported_by' or rel['basis'] != 'observed'
                            or 'subject_anchors' in rel or rel.get('contact_scope') != 'evidence_frames'
                            or not isinstance(samples, list) or not samples):
                        raise ValueError('Image contact witnesses require one observed part anchor')
                    contact_frames = set()
                    for sample in samples:
                        if not isinstance(sample, dict):
                            raise ValueError('Invalid source contact sample')
                        t = sample.get('frame')
                        uv = np.asarray(sample.get('uv'), dtype=float)
                        if (type(t) is not int or t not in evidence or t in contact_frames or uv.shape != (2,)
                                or not np.isfinite(uv).all() or np.any((uv < 0.) | (uv > 1.))):
                            raise ValueError('Invalid source contact position or frame')
                        contact_frames.add(t)
                for endpoint in ('subject', 'object'):
                    part = rel.get(endpoint+'_part')
                    span = rel.get(endpoint+'_span')
                    landmark = rel.get(endpoint+'_landmark')
                    if landmark is not None and (not isinstance(landmark,str) or not landmark or span is not None):
                        raise ValueError('Use a named landmark or a normalized span for an occlusion endpoint')
                    if rel['kind'] != 'supported_by' and (part is not None or span is not None or landmark is not None):
                        if rel['kind'] != 'occludes' or rel['basis'] != 'observed' or not rel.get('source_regions'):
                            raise ValueError('Local occlusion needs observed source regions')
                        if not isinstance(part, str) or not part:
                            raise ValueError('Local occlusion needs a named part')
                        if span is not None and (not isinstance(span, list) or len(span) != 2
                                or any(type(x) not in (int, float) for x in span)
                                or not 0 <= span[0] < span[1] <= 1):
                            raise ValueError('Local span must be a normalized interval')
                if rel.get('nonpenetrating') and (rel['kind'] != 'occludes' or rel['basis'] != 'observed'):
                    raise ValueError('Clearance needs a source-observed occlusion pair')
                if rel.get('enforce_local_order') and not (
                        rel['kind'] == 'occludes' and rel['basis'] == 'observed' and rel.get('source_regions')):
                    raise ValueError('Enforced local order requires a source-observed occlusion region')
                if rel.get('require_overlap') and not (rel['kind'] == 'occludes' and rel.get('source_regions')
                        and (rel.get('nonpenetrating') or (rel.get('subject_part') and rel.get('object_part')))):
                    raise ValueError('Required overlap needs local source regions and a part or solid pair')
                if 'source_regions' in rel:
                    regions = rel['source_regions']
                    if rel['kind'] != 'occludes' or rel['basis'] != 'observed' or not regions:
                        raise ValueError('Source regions require observed occlusion')
                    for region in regions:
                        polygon = np.asarray(region['polygon'], float)
                        if (type(region['frame']) is not int or region['frame'] not in evidence
                                or polygon.ndim != 2 or polygon.shape[1:] != (2,) or len(polygon) < 3
                                or not np.isfinite(polygon).all() or np.any((polygon < 0) | (polygon > 1))):
                            raise ValueError('Occluder region needs a valid polygon on a source evidence frame')
    return groups


def surface_local(anchor, surface):
    offset = anchor.reshape(len(surface), -1, 3) - surface[:, None, :3, 3]
    return torch.linalg.solve(surface[:, :3, :3], offset.transpose(1, 2)).transpose(1, 2)


def support_residual(anchor, surface):
    """Signed distance to the top and overflow beyond its finite footprint."""
    axes = surface[:, :3, :3]
    size = torch.linalg.vector_norm(axes, dim=1)
    local = surface_local(anchor, surface)
    across = torch.relu(local[..., [0, 2]].abs() - .5) * size[:, None, [0, 2]]
    vertical = (local[..., 1] - .5) * size[:, None, 1]
    transverse_size = size[:, [0, 2]].amin(dim=1).detach()
    residual = torch.cat([across, vertical[..., None]], dim=-1) / transverse_size[:, None, None]
    return residual[:, 0] if anchor.ndim == 2 else residual


def seed_face_support(root, part, surface, anchors, active, shown, keys):
    """Align a declared box face with its support and preserve the approach."""
    from scipy.spatial.transform import Rotation
    from .temporal_occupancy import visible_spans
    from . import spline_box, spline_joint

    normal = surface[:, :3, 1].copy()
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    center = anchors.mean(0)
    axis = int(np.argmin(np.ptp(anchors, axis=0)))
    side = -np.sign(center[axis]) * part[:, :3, axis]
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    facing = np.einsum('nij,nj->ni', root[:, :3, :3], side)
    cross = np.cross(facing, normal)
    sine = np.linalg.norm(cross, axis=1)
    cosine = (facing * normal).sum(1)
    direction = np.divide(cross, sine[:, None], out=np.zeros_like(cross), where=sine[:, None] > 1e-8)
    opposite = (sine <= 1e-8) & (cosine < 0)
    direction[opposite] = surface[opposite, :3, 0] / np.linalg.norm(surface[opposite, :3, 0], axis=1, keepdims=True)
    angle = np.arctan2(sine, cosine)
    correction = direction * angle[:, None]
    rotation = Rotation.from_rotvec(correction).as_matrix() @ root[:, :3, :3]
    offset = np.einsum('nij,j->ni', part[:, :3, :3], center) + part[:, :3, 3]
    contact = np.einsum('nij,nj->ni', rotation, offset) + root[:, :3, 3]
    top = surface[:, :3, 3] + surface[:, :3, 1]/2
    displacement = ((top-contact)*normal).sum(1)[:, None]*normal
    for span in visible_spans(shown):
        for phase in visible_spans(active[span]):
            start, end = span.start + phase.start, span.start + phase.stop
            before = max((t for t in keys if span.start <= t < start), default=start)
            after = min((t for t in keys if end <= t < span.stop), default=end-1)
            indices = np.arange(before, after+1)
            weights = np.ones(len(indices))
            if before < start:
                weights[:start-before] = (indices[:start-before]-before)/(start-before)
            if after >= end:
                weights[end-before:] = (after-indices[end-before:])/(after-end+1)
            nearest = indices.clip(start, end-1)
            root[indices, :3, :3] = Rotation.from_rotvec(correction[nearest]*weights[:, None]).as_matrix() @ root[indices, :3, :3]
            root[indices, :3, 3] += displacement[nearest]*weights[:, None]
    return root


def seed_traversal(roots, a, passage, keys, shown, *, root_is_support_point=False):
    """Adjust depth on the same image rays, using sparse passage-relative keys."""
    frames = np.asarray([key['frame'] for key in keys])
    if not shown[frames[0]:frames[-1]+1].all():
        raise ValueError('Traversal needs a continuous source-supported span')
    origin = np.asarray(passage['origin'])
    inward = np.asarray(passage['inward'])
    width = passage['width']
    distance = np.asarray([key['distance'] for key in keys])*width
    idx = np.arange(frames[0], frames[-1]+1)
    camera = a['c2w'][idx,:3,3]
    rays = roots[idx]-camera
    target = np.interp(idx, frames, distance)
    denominator = rays@inward
    ratio = np.divide(target-(camera-origin)@inward, denominator,
                      out=np.full(len(idx), np.nan), where=np.abs(denominator)>1e-8)
    if not np.isfinite(ratio).all() or (ratio <= 0).any():
        raise ValueError('Traversal would place the subject behind the camera')
    corrected = roots.copy()
    corrected[idx] = camera+rays*ratio[:,None]
    # The zero key is an observed crossing. Keep the root in the opening,
    # with slack near the jambs for the width of the coarse body proxy.
    right = np.asarray(passage['right'])
    across = (corrected[idx]-origin)@right
    influence = np.maximum(0, 1-np.abs(target)/width)
    corrected[idx] += ((np.clip(across, -.33*width, .33*width)-across)*influence)[:,None]*right
    if root_is_support_point and passage.get('height') is not None:
        up = np.asarray(passage['up'])
        above = (corrected[idx]-origin)@up
        corrected[idx] += (np.maximum(.015*width-above, 0)*influence)[:,None]*up
    return corrected, idx, target, ratio


def support_anchor_points(part, anchors, spline=False):
    if not spline:
        return anchors @ part[:, :3, :3].transpose(1, 2) + part[:, None, :3, 3]
    rings = part.reshape(len(part), -1, 4, 3)
    station = ((anchors[:, 0]+.5)*(rings.shape[1]-1)).round().long()
    selected = rings[:, station]
    up_edge = selected[:, :, 1]-selected[:, :, 0]
    across = selected[:, :, 0]-selected[:, :, 3]
    return selected.mean(2) + anchors[:, 1, None]*up_edge + anchors[:, 2, None]*across


def project_world_points(points, camera, intrinsics, image_wh):
    projected = (camera[:,:3,:3] @ points[:,:,None])[:,:,0]+camera[:,:3,3]
    pixels = (intrinsics @ projected[:,:,None])[:,:,0]
    return (pixels[:,:2]/pixels[:,2:].clamp_min(1e-5)+.5)/image_wh


def crop_projection_residual(uv, extent, axis, reverse, dimension):
    """Fit the visible extent without prescribing how much geometry lies outside."""
    coordinates = uv[..., axis].flatten(1)
    if reverse:
        coordinates = 1.-coordinates
    near, far = coordinates.amin(1), coordinates.amax(1)
    boundary_error = torch.relu(near-1/dimension)
    extent_error = torch.relu(abs(far-extent)-torch.maximum(.04*torch.ones_like(extent), .20*extent))
    return (boundary_error.square()*4 + extent_error.square()).mean()


def refine(scene_path, interaction_path, recipe_path, source_video, out, steps=160, device='cuda',
           *, source_crops=None, full_scene_occlusion=False):
    from .scene import load_scene, load_observations, validate_scene
    from .geometry import scene_parts, render_parts
    from .joint_visibility_v20 import soft_hit
    from .ownership_evidence import clipped_observation_frames, source_owners
    from .continuous_crop import EDGES, validate_crop
    from .contact_geometry import contact_cost, sampled_patch
    from .source_visibility_constraints import ordinal_residual
    from .temporal_occupancy import visible_spans
    from . import finite_barrier, spline_box, spline_joint, terrain
    scene, _, a = load_scene(scene_path)
    if scene.get('interaction_refinement'):
        raise ValueError('Refit from the original pre-interaction scene to retain the adjustment budget')
    n, H, W = a['depth'].shape
    if not 1 <= steps <= 1000:
        raise ValueError('Invalid interaction compute budget')
    document = read_json(interaction_path)
    passages = scene.get('passages', {})
    walls = {e['id'] for e in scene['entities'] if e['motion'] == 'static'
             and e['initialization'].get('representation') == 'layout_surface'
             and e['initialization'].get('role') == 'wall'}
    groups = validate(document, recipe_path, source_video, verify(scene['geometry_manifest']),
                      {e['id'] for e in scene['entities']}, n, passages, walls)
    _, _, _, _, masks, ids = load_observations(verify(scene['geometry_manifest']), verify(scene['hypothesis']), verify(scene['masks_manifest']))
    source_masks = masks
    if scene.get('source_masks'):
        from .contracts import validate_masks
        with np.load(verify(scene['source_masks']), allow_pickle=False) as archive:
            source_masks = archive['masks']
            source_ids = archive['ids'].tolist()
        validate_masks(source_masks, source_ids, a)
        if source_ids != ids or np.any(masks & ~source_masks):
            raise ValueError('Assigned masks must be subsets of the same source instances')
    p = new_run(out)
    torch.set_num_threads(8)
    start = time.monotonic()
    f = lambda value: torch.as_tensor(np.asarray(value), dtype=torch.float32, device=device)
    scale = float(np.median(a['depth']))
    entities = {e['id']: e for e in scene['entities']}
    crop_targets = {}
    uncropped_targets = {}
    for eid, spans in (source_crops or {}).items():
        if eid not in entities or entities[eid]['motion'] == 'static':
            continue
        entity = entities[eid]
        shown = np.asarray(entity.get('exists', entity['renderable']), bool)
        for span in spans:
            validate_crop(span, n, shown)
            axis, reverse = EDGES[span['side']]
            frames = torch.as_tensor([row['frame'] for row in span['samples']], device=device)
            extent = f([row['inward_extent'] for row in span['samples']])
            crop_targets.setdefault(eid, []).append((frames, extent, axis, reverse, (W,H)[axis]))
            context = span.get('visible_context', ())
            if context:
                cue_frames = torch.as_tensor([row['frame'] for row in context], device=device)
                safe_gap = f([min(row['inward_gap']*.5, .02) for row in context])
                uncropped_targets.setdefault(eid, []).append((cue_frames, safe_gap, axis, reverse))

    freedoms = {m['entity']: m.get('adjust', []) for g in groups for m in g['members']}
    terrain_entities = {e['id'] for e in entities.values() if any(p['kind'] == 'terrain' for p in e['parts'])}
    terrain_supports = {
        rel['subject'] for group in groups for phase in group['phases'] for rel in phase['relations']
        if rel['kind'] == 'supported_by' and any(
            part['kind'] == 'terrain' and part['id'] == rel['object_part']
            for part in entities[rel['object']]['parts'])
    }
    # A terrain approximation cannot overrule an independently established rigid pose.
    from .terrain import has_independent_rigid_pose
    protected_terrain_subjects = {
        eid for eid in terrain_supports
        if has_independent_rigid_pose(entities[eid])
    }
    for eid in protected_terrain_subjects:
        freedoms[eid] = []
    corridor_specs = {}
    for group in groups:
        for phase in group['phases']:
            for event in phase.get('passage_events', []):
                if event.get('corridor'):
                    subject = event['subject']
                    if subject in corridor_specs:
                        raise ValueError('Use one ordered corridor per sweep')
                    corridor_specs[subject] = (phase, event)

    traversals = {}
    face_supports = {}
    foreground = []
    for group in groups:
        for phase in group['phases']:
            for rel in phase['relations']:
                if rel['kind'] == 'traverses':
                    traversals.setdefault(rel['subject'], []).append(rel)
                if rel['kind'] == 'supported_by' and len(rel.get('subject_anchors', [])) == 4:
                    face_supports.setdefault(rel['subject'], []).append((phase['frames'], rel))
                if rel['kind'] == 'in_front_of':
                    foreground.append((phase['frames'], rel))
    traversal_fit = []
    corners = f(np.array(np.meshgrid(*[[-.5, .5]]*3)).reshape(3, -1).T)
    camera = f(np.linalg.inv(a['c2w']))
    K = f(a['K'])
    up = f(scene['ground_normal'])
    states = {}; parameters = []
    camera_origins = f(a['c2w'][:, :3, 3])
    for eid, e in entities.items():
        root = np.array(e['entity_to_world'])
        static = len(root) == 1
        if static:
            root = np.repeat(root, n, axis=0)
        deformation = e.get('deformation', {})
        is_spline = deformation.get('schema') == spline_box.SCHEMA
        parts = np.asarray(deformation.get('part_to_entity', [[v['canonical_to_entity'] for v in e['parts']]]))
        if len(parts) == 1:
            parts = np.repeat(parts, n, axis=0)
        adjust = freedoms.get(eid, [])
        if adjust and any(part['kind'] == 'terrain' for part in e['parts']):
            raise ValueError('Source-fitted terrain remains fixed during interaction refinement')
        if not is_spline and set(adjust).intersection({'axis_shape','section_size'}):
            raise ValueError('Sweep adjustment requires a spline proxy')
        if 'box_extent' in adjust and (e['motion'] == 'deformable' or len(e['parts']) != 1 or e['parts'][0]['kind'] != 'box'):
            raise ValueError('Extent refinement requires one rigid occupancy box')
        # Sparse time knots, shared static root, no per-case coordinates or rates.
        shown = np.asarray(e.get('renderable', [True]*n), dtype=bool)
        note = e.get('initialization', {})
        keys = note.get('temporal_occupancy', {}).get('keyframes', [])
        if is_spline:
            keys = sorted(set(keys) | set(deformation.get('fit_frames', []))
                          | {key['frame'] for key in deformation.get('track_keys', [])})
        for (first, last), rel in face_supports.get(eid, []):
            support = entities[rel['object']]
            if static or 'root' not in adjust or support['motion'] != 'static' or e['motion'] != 'rigid':
                continue
            subject_part = next((part for part in e['parts'] if part['id'] == rel['subject_part']), None)
            object_part = next((part for part in support['parts'] if part['id'] == rel['object_part']), None)
            if (subject_part is None or object_part is None or subject_part['kind'] != 'box'
                    or object_part['kind'] == 'terrain'
                    or support['initialization'].get('representation') == 'layout_surface'):
                continue
            surface = np.asarray(support['entity_to_world'][0]) @ np.asarray(object_part['canonical_to_entity'])
            anchors = np.asarray(rel['subject_anchors'])
            active = (np.arange(n) >= first) & (np.arange(n) <= last) & shown & np.asarray(support['renderable'])
            start_keys = sorted(set(keys) | set(note.get('spatial_lift', {}).get('rigid_pose', {}).get('keyframes', [])))
            root = seed_face_support(root, np.broadcast_to(np.asarray(subject_part['canonical_to_entity']), (n, 4, 4)),
                                     np.broadcast_to(surface, (n, 4, 4)), anchors, active, shown, start_keys)
        scale_votes = []
        for rel in traversals.get(eid, []):
            if static:
                raise ValueError('A static subject cannot traverse a passage')
            passage = passages[rel['object']]
            root_is_support_point = deformation.get('schema') == 'scene_baseline.articulated_proxy.v15'
            root[:, :3, 3], idx, target, ratio = seed_traversal(
                root[:, :3, 3], a, passage, rel['keys'], shown, root_is_support_point=root_is_support_point)
            measured = np.asarray(e.get('observed', shown))[idx]
            scale_votes.extend(ratio[measured].tolist())
            traversal_fit.append((eid, rel['object'], idx, target, passage, root_is_support_point))
        # A change in lifting depth changes the inferred metric scale.
        # Use one size for the whole identity, based only on observed frames.
        size_factor = float(np.median(scale_votes)) if scale_votes else 1.
        parts = parts.copy()
        parts[:, :, :3] *= size_factor
        if static:
            basis = np.ones((n, 1))
        else:
            blocks = []
            for span in visible_spans(shown):
                knots = sorted({span.start, span.stop-1, *(t for t in keys if span.start <= t < span.stop)})
                block = np.zeros((n, len(knots)))
                block[span] = np.stack([np.interp(np.arange(span.start, span.stop), knots, weight)
                                        for weight in np.eye(len(knots))], axis=-1)
                blocks.append(block)
            basis = np.concatenate(blocks, axis=1) if blocks else np.zeros((n, 1))
        delta = torch.nn.Parameter(f(np.zeros((basis.shape[1], 3))), requires_grad='root' in adjust)
        extent = torch.nn.Parameter(f(np.zeros(3)), requires_grad='box_extent' in adjust)
        log_scale = torch.nn.Parameter(f(0), requires_grad='shared_scale' in adjust and not static)
        if 'tilt' in adjust and (e['motion'] != 'rigid' or 'root' not in adjust):
            raise ValueError('Tilt needs an adjustable rigid root')
        tilt = torch.nn.Parameter(f(np.zeros((basis.shape[1], 2))), requires_grad='tilt' in adjust)
        parameters.extend(v for v in (delta, extent, log_scale, tilt) if v.requires_grad)
        state = states[eid] = dict(root=f(root), local=f(parts), basis=f(basis), delta=delta, extent=extent, log_scale=log_scale,
                           static=static, kinds=[v['kind'] for v in e['parts']], size_factor=size_factor, tilt=tilt,
                           terrain={i: terrain.contact_triangles(f(v['vertices']), torch.as_tensor(v['faces'], device=device))
                                    for i, v in enumerate(e['parts']) if v['kind'] == 'terrain'},
                           shown=torch.as_tensor(shown, device=device))
        if is_spline:
            controls = f(deformation['controls']) * size_factor
            section = f(spline_box.section_dimensions(deformation) * size_factor)
            rectangular = 'section_size' in deformation
            section_parameters = np.zeros(2) if rectangular else 0.
            local_to_world = f(root[:, :3, :3])
            axial = f(np.linspace(-1., 1., controls.shape[1]))
            # Three smooth modes let the ends move separately in depth.
            modes = torch.stack((axial, axial.square(), axial**3), -1)
            section_change = torch.nn.Parameter(f(section_parameters), requires_grad='section_size' in adjust)

            sampling, derivative = spline_joint.sampling_basis(controls.shape[1])
            width_samples = deformation.get('section_samples', [])
            direction = state['root'][:, :3, 3] - camera_origins
            plane_normal = deformation.get('ground_normal')
            if plane_normal is not None:
                plane_normal = f(plane_normal)
                direction = direction - (direction @ plane_normal)[:, None]*plane_normal
            track = deformation.get('track_keys', [])
            directions = torch.nn.functional.normalize(direction[:, None], dim=-1)
            if track and plane_normal is not None:
                lateral = torch.linalg.cross(plane_normal.expand_as(direction), directions[:, 0])
                directions = torch.stack((directions[:, 0], lateral), dim=1)
                modes = modes - modes.mean(0)
            axial_depth = torch.nn.Parameter(
                f(np.zeros((basis.shape[1], modes.shape[1], directions.shape[1]))),
                requires_grad='axis_shape' in adjust)
            parameters.extend(v for v in (section_change, axial_depth) if v.requires_grad)
            track_frames = torch.as_tensor([key['frame'] for key in track for _ in key['stations']],
                                           dtype=torch.long, device=device)
            track_positions = f([u for key in track for u in key['stations']])*(len(sampling)-1)
            state.update(reference_length=deformation.get('reference_length'), spline=True, kinds=['spline'], controls=controls, section=section,
                         plane_normal=plane_normal, rectangular=rectangular,
                         axial_depth=axial_depth, section_change=section_change,
                         directions=directions @ local_to_world,
                         track_frames=track_frames, track_positions=track_positions,
                         track_points=f([point for key in track for point in key['points']]),
                         section_reference=f(deformation['section_reference']), modes=modes,
                         sampling=f(sampling), derivative=f(derivative),
                         faces=torch.as_tensor(spline_box.mesh_faces(len(sampling)).copy(), device=device),
                         width_frames=torch.as_tensor([v['frame'] for v in width_samples], dtype=torch.long, device=device),
                         width_stations=torch.as_tensor([round(v['station']*(len(sampling)-1)) for v in width_samples], dtype=torch.long, device=device),
                         width_target=f([v['width'] for v in width_samples]),
                         width_normal=f([v['normal'] for v in width_samples]))
    for eid, (phase, event) in corridor_specs.items():
        state = states[eid]
        obstacle = states[event['object']]
        if (freedoms.get(event['object']) or not state.get('spline') or state['plane_normal'] is None
                or state['reference_length'] is None or not obstacle['static']
                or 'axis_shape' not in freedoms[eid]):
            raise ValueError('A ground corridor needs an adjustable planar fixed-length sweep and a fixed obstacle')
        names = [item['id'] for item in entities[event['object']]['parts']]
        gates = event['corridor']
        if any(gate['object_part'] not in names for gate in gates):
            raise ValueError('Corridor references an unmodeled obstacle part')
        indices = [names.index(gate['object_part']) for gate in gates]
        transforms = (obstacle['root'][0,None] @ obstacle['local'][0,indices]).detach()
        # The corridor mode uses the horizontal disks of upright round obstacles.
        # Other geometry retains the existing rigid/vertical passage path.
        if any(obstacle['kinds'][index] != 'cylinder' for index in indices):
            raise ValueError('A ground sweep corridor needs upright cylindrical obstacles')
        axes = transforms[:, :3, :3]
        sizes = axes.norm(dim=1)
        if (torch.abs((axes[:,:,1] / sizes[:,1,None]) @ up) < .99).any():
            raise ValueError('Ground corridor cylinders must be upright')
        forward, lateral = route_corridor.obstacle_axes(obstacle['root'][0,:3,:3],event['axis'],up)
        origin = transforms[0,:3,3]
        centers = transforms[:,:3,3]-origin
        along, across = centers@forward, centers@lateral
        if (along.diff() <= 1e-5).any():
            raise ValueError('Corridor obstacles must be ordered in the direction of travel')
        first, last = phase['frames']
        sign = torch.sign(((camera_origins[first:last+1].mean(0)-origin) @ lateral)).item()
        if sign == 0:
            raise ValueError('Camera side of the corridor is ambiguous')
        signs = f([sign if gate['side']=='near' else -sign for gate in gates])
        # The larger transverse radius conservatively bounds elliptical cylinders.
        radius = sizes[:,[0,2]].amax(1)/2
        length = state['reference_length']
        pad = max(2.5*length, float(along[-1]-along[0])*.3)
        route_start, route_end = float(along[0])-pad, float(along[-1])+pad
        margins = radius+state['section'][1]/2
        waypoints = torch.stack((along, across+signs*1.18*margins),-1)
        x, y, modes = route_corridor.seed_path(route_start,route_end,waypoints.cpu().numpy(),
                                                       float(state['section'][1]))
        x, y, modes = f(x), f(y), f(modes)
        extras = [i for i, kind in enumerate(obstacle['kinds'])
                  if kind == 'cylinder' and i not in indices]
        extra = (obstacle['root'][0,None] @ obstacle['local'][0,extras]).detach()
        extra_axes = extra[:, :3, :3]
        extra_sizes = extra_axes.norm(dim=1)
        upright = ((extra_axes[:,:,1]/extra_sizes[:,1,None])@up).abs() > .99
        extra = extra[upright]
        extra_sizes = extra_sizes[upright]
        relative = extra[:,:3,3]-origin
        nearby_disks = torch.stack((relative@forward,relative@lateral),-1)
        # Unknown sides stay free. Give neighboring solids a smooth local
        # control whose motion vanishes at every source-constrained gate.
        width = state['section'][1]
        distance = (x[:,None]-nearby_disks[:,0]).abs()/(3*width)
        extra_modes = (1-distance).clamp_min(0).square()*(1+2*distance.clamp_max(1))
        extra_modes *= ((x[:,None]-along).abs().amin(1)/width).clamp_max(1).square()[:,None]
        seed_height = (state['root'][state['shown'],:3,3] @ up).median()-origin@up
        path = origin+x[:,None]*forward+y[:,None]*lateral+seed_height*up
        path_canvas = path @ camera[:,:3,:3].transpose(1,2)+camera[:,None,:3,3]
        path_uv = path_canvas @ K.transpose(1,2)
        path_uv = (path_uv[...,:2]/path_uv[...,2:].clamp_min(1e-5)+.5)/f([W,H])
        root_uv = project_world_points(state['root'][:,:3,3], camera, K, f([W,H]))
        arc = torch.cat((x.new_zeros(1),path.diff(dim=0).norm(dim=-1).cumsum(0)))
        frames = np.flatnonzero(state['shown'].cpu().numpy())
        if not len(frames) or np.any(np.diff(frames) != 1):
            raise ValueError('A ground corridor needs one continuous visible span')
        tracks = zip(state['track_frames'].tolist(),
                     (state['track_positions']/(len(state['sampling'])-1)).tolist(),
                     state['track_points'].tolist())
        station_sign = event.get('station_sign', 1)
        initial_s = route_corridor.initial_progress(path_uv.cpu().numpy(), root_uv.cpu().numpy(),
                                                     arc.cpu().numpy(), length, tracks, frames,
                                                     station_sign=station_sign)
        pace = torch.nn.Parameter(f(np.zeros(len(frames))))
        path_shape = torch.nn.Parameter(f(np.zeros(modes.shape[1]+extra_modes.shape[1])))
        gate_width = margins.detach()
        lift = torch.nn.Parameter(f(0.))
        body_length = torch.nn.Parameter(f(0.))
        parameters = [value for value in parameters
                      if all(value is not state[key] for key in ('delta','axial_depth','log_scale'))]
        parameters.extend((pace,path_shape,lift,body_length))
        state['corridor'] = dict(origin=origin, forward=forward, lateral=lateral, x=x, y=y,
            modes=modes, height=seed_height, initial_s=f(initial_s), frames=frames, pace=pace, station_sign=station_sign,
            shape=path_shape, lift=lift, length=body_length, radius=radius, signs=signs,
            disks=torch.stack((along,across),-1), gate_samples=torch.searchsorted(x,along),
            gate_width=gate_width, extra_modes=extra_modes, nearby_disks=nearby_disks,
            nearby_radii=extra_sizes[:,[0,2]].amax(1)/2, nearby_ids=[names[i] for i, keep in
                zip(extras, upright.tolist()) if keep])
    if not parameters:
        if not protected_terrain_subjects:
            raise ValueError('No adjustable interaction variables')
        write_json(p/'scene.json', scene)
        write_json(p/'report.json', dict(hypotheses=reference(interaction_path),
                   protected_terrain_subjects=sorted(protected_terrain_subjects), steps=0, automatic_acceptance=False))
        return p/'scene.json'

    def corridor_controls(state):
        route = state['corridor']
        width = state['section'][1]
        width_now = width * state['section_change'].expand(2)[1].exp()
        margin = route['radius'] + width_now/2
        # Keep the path on the declared side with room for its current width.
        # Updating the section cannot make the crossing switch sides.
        free = route['shape'][:route['modes'].shape[1]]
        signed_gate_offset = ((margin-route['gate_width']*1.18)
                              + torch.nn.functional.softplus(free[1:-1])*route['gate_width']*.26)
        offsets = route['modes'] @ torch.cat((free[:1]*width,
            signed_gate_offset*route['signs'],free[-1:]*width))
        offsets = offsets + route['extra_modes'] @ (
            route['shape'][len(free):].tanh()*width*3)
        path2d = torch.stack((route['x'],route['y']+offsets),-1)
        arc = torch.cat((offsets.new_zeros(1), path2d.diff(dim=0).norm(dim=-1).cumsum(0)))
        progress = route_corridor.sample_progress(route['pace'],route['initial_s'],width)
        length = state['reference_length']*route['length'].clamp(-.4,.85).exp()
        frames = route['frames']
        if len(frames) != n:
            lookup = np.searchsorted(frames, np.arange(n)).clip(0,len(frames)-1)
            progress = progress[lookup]
        path = (route['origin'] + path2d[...,0,None]*route['forward']
                + path2d[...,1,None]*route['lateral']
                + (route['height']+width*route['lift'])*up)
        controls = route_corridor.sweep_controls(path,arc,progress,length,state['controls'].shape[1],route['station_sign'])
        return controls, path2d, path, progress, length

    def fitted_root(state, delta, log_scale, tilt):
        root = state['root'].clone()
        origin = state['root'][:, :3, 3]
        displacement = (origin-camera_origins)*(log_scale.exp()-1) + state['basis'] @ delta * scale
        normal = state.get('plane_normal')
        if normal is not None:
            height = displacement @ normal
            visible = state['shown'].to(height.dtype)
            shared_height = (height*visible).sum()/visible.sum().clamp_min(1)
            displacement = displacement + (shared_height-height)[:, None]*normal
        root[:, :3, 3] = origin + displacement
        if state['tilt'].requires_grad:
            x, z = (state['basis'] @ tilt).unbind(-1)
            zero = torch.zeros_like(x)
            skew = torch.stack([zero, -z, zero, z, zero, -x, zero, x, zero], -1).reshape(n, 3, 3)
            root[:, :3, :3] = state['root'][:, :3, :3] @ torch.matrix_exp(skew)
        return root

    def spline_offset(state, axial_depth):
        modes_at_frames = torch.einsum('tk,kmq,sm->tsq', state['basis'], axial_depth, state['modes'])
        return modes_at_frames @ state['directions'] * state['section'].mean()

    def spline_shape(state, axial_depth, section_change, log_scale):
        controls = state['controls'] + spline_offset(state, axial_depth)
        if state['reference_length'] is not None:
            # Preserve station identities and distribute arc length along the body.
            tangents = torch.nn.functional.normalize(controls.diff(dim=1), dim=-1)
            segments = tangents * (state['reference_length'] / (controls.shape[1]-1))
            chain = torch.cat((torch.zeros_like(controls[:, :1]), segments.cumsum(1)), 1)
            mid = controls.shape[1]//2
            controls = chain - chain[:, mid:mid+1] + controls[:, mid:mid+1]
        return controls*log_scale.exp(), state['section']*(section_change+log_scale).exp()

    def matrices():
        result = {}
        for eid, state in states.items():
            local = state['local']
            root = fitted_root(state, state['delta'], state['log_scale'], state['tilt'])
            if state.get('spline'):
                controls, section = spline_shape(state, state['axial_depth'], state['section_change'], state['log_scale'])
                if 'corridor' in state and use_corridor:
                    controls = corridor_controls(state)[0]
                    world = spline_joint.swept_vertices(controls, up.expand(n,3), section,
                                                        state['sampling'],state['derivative'])
                else:
                    mesh = spline_joint.swept_vertices(controls, state['section_reference'], section,
                                                       state['sampling'], state['derivative'])
                    world = mesh @ root[:, :3, :3].transpose(1, 2) + root[:, None, :3, 3]
                result[eid] = world[:, None]
                continue
            axes = local[:, :, :3, :3] * state['extent'].exp()
            local = torch.cat([torch.cat([axes, local[:, :, :3, 3:]], -1)*state['log_scale'].exp(),
                               local[:, :, 3:]], -2)
            result[eid] = root[:, None] @ local
        return result

    def vertices(matrix):
        if matrix.shape[-1] == 3:
            return matrix
        return torch.einsum('npij,vj->npvi', matrix[:, :, :3, :3], corners) + matrix[:, :, None, :3, 3]

    def project(world):
        xyz = torch.einsum('nij,npvj->npvi', camera[:, :3, :3], world) + camera[:, None, None, :3, 3]
        uv = torch.einsum('nij,npvj->npvi', K, xyz)
        return uv[..., :2] / uv[..., 2:].clamp_min(1e-5) / f([W, H])

    use_corridor = False
    initial = matrices()
    use_corridor = True
    initial_uv = {eid: project(vertices(value)).detach() for eid, value in initial.items() if eid in freedoms}
    relations = []
    supports = []
    source_contacts = []
    for g in groups:
        for phase in g['phases']:
            gate = torch.zeros(n, dtype=torch.bool, device=device);gate[phase['frames'][0]:phase['frames'][1]+1] = True
            for rel in phase['relations']:
                if rel['kind'] == 'supported_by':
                    subject, obj = rel['subject'], rel['object']
                    source_parts = [part['id'] for part in entities[subject]['parts']]
                    target_parts = [part['id'] for part in entities[obj]['parts']]
                    if rel['subject_part'] not in source_parts or rel['object_part'] not in target_parts:
                        raise ValueError('Support relation refers to an absent part')
                    j = target_parts.index(rel['object_part'])
                    if states[obj]['kinds'][j] not in ('box', 'plane', 'terrain'):
                        raise ValueError('Support requires a finite surface')
                    i = source_parts.index(rel['subject_part'])
                    multi = 'subject_anchors' in rel
                    if multi and states[subject]['kinds'][i] not in ('box', 'spline'):
                        raise ValueError('Edge or face support requires a rigid box part')
                    anchors = f(rel['subject_anchors'] if multi else [rel['subject_anchor']])
                    samples = rel.get('source_contacts', ())
                    visible = states[subject]['shown'] & states[obj]['shown']
                    samples = [row for row in samples if bool(visible[row['frame']])]
                    if subject in protected_terrain_subjects and obj in terrain_entities:
                        continue
                    part = entities[obj]['parts'][j]
                    layout_plane = (part['kind'] == 'plane' and
                                    entities[obj]['initialization'].get('representation') == 'layout_surface')
                    patch = rel.get('contact_patch') if states[subject]['kinds'][i] == 'box' else None
                    patch_frames = torch.zeros_like(gate)
                    if samples:
                        frames = [row['frame'] for row in samples]
                        candidates = f(sampled_patch(rel['subject_anchor'], patch)) if patch else anchors
                        if patch:
                            patch_frames[frames] = True
                        source_contacts.append((subject, i, candidates, frames, f([row['uv'] for row in samples]),
                                                obj, j, layout_plane, patch is not None))
                    support_gate = gate
                    if rel.get('contact_scope') == 'evidence_frames':
                        support_gate = torch.zeros_like(gate)
                        support_gate[rel['evidence_frames']] = True
                    supports.append((subject, i, anchors, obj, j, support_gate, multi, layout_plane,
                                     rel.get('tangent_motion') == 'follow', rel['basis'], patch_frames))
                else:
                    relations.append((rel, gate))
    wall_constraints = []
    def add_foreground(rel, gate, basis, center, orientation=1.):
        subject, wall = rel['subject'], rel['object']
        active = gate & states[subject]['shown'] & states[wall]['shown']
        if active.any():
            side = torch.where((camera_origins-center) @ basis[:, 2] >= 0, 1., -1.)
            wall_constraints.append((rel, active, basis, side*orientation))

    for (first, last), rel in foreground:
        frames = torch.arange(n, device=device)
        pose = np.asarray(entities[rel['object']]['entity_to_world'][0])
        add_foreground(rel, (frames >= first) & (frames <= last),
                       f(pose[:3,:3]), f(pose[:3,3]))

    # A projected overlap with a static solid can have an observed depth order
    # while still intersecting it. Reuse the structural separation inequality
    # with the side of the observed occlusion, including the obstacle's thickness.
    for rel, gate in relations:
        if not rel.get('nonpenetrating'):
            continue
        for body, solid, order in ((rel['subject'], rel['object'], 1.),
                                   (rel['object'], rel['subject'], -1.)):
            if states[body]['static'] or not states[solid]['static'] or 'root' not in freedoms.get(body, []):
                continue
            pose = states[solid]['root'][0]
            basis, center = pose[:3,:3], pose[:3,3]
            gaze = camera_origins[gate].mean(0)-center
            tangent = gaze-(gaze@up)*up
            axis = int(((tangent@basis).abs()*(1-(up@basis).abs())).argmax())
            separation_basis = basis[:, [(axis+1)%3,(axis+2)%3,axis]]
            add_foreground(dict(rel, subject=body, object=solid), gate, separation_basis, center, order)

    def wall_clearance(allmat, rel, basis, side):
        subject = vertices(allmat[rel['subject']]) @ basis
        wall = vertices(allmat[rel['object']]) @ basis
        subject_lo, subject_hi = subject.amin(2), subject.amax(2)
        wall_lo, wall_hi = wall.amin(2), wall.amax(2)
        lateral = torch.maximum(subject_lo[:, :, None, :2]-wall_hi[:, None, :, :2],
                                wall_lo[:, None, :, :2]-subject_hi[:, :, None, :2]).amax(-1)
        depth = ((subject[..., 2]*side[:, None, None]).amin(2)[:, :, None] -
                 (wall[..., 2]*side[:, None, None]).amax(2)[:, None, :])
        return torch.maximum(lateral, depth).amin((1, 2))

    source_relations = [rel for rel, _ in relations if rel.get('source_regions')]
    owner_masks = source_owners(masks, ids, source_relations)
    local_owners = source_owners(masks[:0], [], source_relations) if source_relations else {}
    adjustable = {eid for eid, adjust in freedoms.items() if adjust}
    from .structure_refinement import polygon_mask

    def local_selector(relation, endpoint):
        eid = relation[endpoint]
        name = relation.get(endpoint+'_part')
        span = relation.get(endpoint+'_span')
        landmark = relation.get(endpoint+'_landmark')
        if landmark:
            if span is not None:
                raise ValueError('Specify an axis landmark or a span')
            declared = entities[eid].get('deformation', {}).get('landmarks', {}).get(landmark)
            if name is None or declared is None:
                raise ValueError(f'Unknown occlusion landmark {eid}/{landmark}')
            span = declared['span']
        if name is None:
            return None, None
        index = next((i for i, part in enumerate(entities[eid]['parts']) if part['id'] == name), None)
        if index is None:
            raise ValueError(f'Unknown occlusion part {eid}/{name}')
        if span is None:
            return index, None
        state = states[eid]
        if not state.get('spline'):
            raise ValueError('A normalized span requires a sweep representation')
        faces = state['faces']
        last_ring = len(state['sampling'])-1
        rings = faces // 4
        low = rings.amin(1) / last_ring
        high = rings.amax(1) / last_ring
        included = ((high > span[0]) & (low < span[1])) | (
            (low == high) & (low >= span[0]) & (high <= span[1]))
        return index, faces[included]

    def sample_rays(mask, limit):
        points = np.zeros((n, limit, 2))
        valid = np.zeros((n, limit), dtype=bool)
        for t in np.flatnonzero(mask.any(axis=(1, 2))):
            yy, xx = np.nonzero(mask[t])
            count = min(limit, len(xx))
            sample = np.linspace(0, len(xx)-1, count).round().astype(int)
            points[t, :count] = np.c_[xx[sample], yy[sample]]
            valid[t, :count] = True
        frames = np.flatnonzero(valid.any(axis=1))
        rays = np.concatenate([points[frames], np.ones((len(frames), limit, 1))], -1)
        local_ray = np.einsum('nij,nsj->nsi', np.linalg.inv(a['K'][frames]), rays)
        directions = np.einsum('nij,nsj->nsi', a['c2w'][frames, :3, :3], local_ray)
        return (torch.as_tensor(frames, device=device), camera_origins[frames, None],
                f(directions), torch.as_tensor(valid[frames], device=device))

    local_targets = []
    for rel in source_relations:
        if not (rel.get('subject_part') or rel.get('object_part')
                or rel.get('nonpenetrating') or rel.get('enforce_local_order')):
            continue
        front, back = rel['subject'], rel['object']
        selectors = local_selector(rel, 'subject'), local_selector(rel, 'object')
        if front not in adjustable and back not in adjustable:
            continue
        region = np.zeros((n, H, W), dtype=bool)
        for item in rel['source_regions']:
            region[item['frame']] |= polygon_mask(item['polygon'], H, W)
        # Use the same exclusive source evidence as the scene-wide objective.
        target = sample_rays(region & owner_masks[front], 48)
        local_targets.append((rel, selectors, target))
    clipped_targets = []
    clipped_pairs = {}
    for rel in source_relations:
        if rel.get('enforce_local_order') and rel['object'] in ids and rel['object'] in adjustable:
            pair = rel['subject'], rel['object']
            clipped_pairs.setdefault(pair, set()).update(item['frame'] for item in rel['source_regions'])
    if clipped_pairs:
        import cv2
        # Use a narrow band around the input amodal projection so a tiny source
        # fragment does not turn the entire image into negative evidence.
        radius = max(2, round(min(H,W)*.012))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1))
        for (front, back), witnessed in sorted(clipped_pairs.items()):
            raw = source_masks[ids.index(back)]
            negative = np.zeros_like(raw)
            for t in clipped_observation_frames(raw, witnessed):
                own = [part for part in scene_parts(scene, t) if part['entity_id'] == back]
                if not own:
                    continue
                _, labels = render_parts(own, a['K'][t], a['c2w'][t], H, W)
                seed = cv2.dilate((labels >= 0).astype(np.uint8), kernel)
                visible_margin = cv2.dilate(raw[t].astype(np.uint8), kernel)
                negative[t] = (seed != 0) & (visible_margin == 0)
            target = sample_rays(negative, 96)
            if len(target[0]):
                clipped_targets.append((front, back, target))
    targets = {}
    for eid, mask in owner_masks.items():
        if eid not in states:
            continue
        # Fixed foreground observations can constrain a moving blocker too.
        mask = mask & states[eid]['shown'].cpu().numpy()[:, None, None]
        if states[eid].get('spline'):
            # Restrict mask evidence to the modeled span. Include the source
            # around the seed so transverse size can grow beyond its outline.
            import cv2
            projected = project(initial[eid]).detach().cpu().numpy()[:, 0].reshape(n, -1, 4, 2)
            for t in np.flatnonzero(mask.any(axis=(1, 2))):
                rings = projected[t] * [W, H]
                centers = rings.mean(1)
                radius = np.median(np.linalg.norm(rings-centers[:, None], axis=-1))
                corridor = np.zeros((H,W), dtype=np.uint8)
                cv2.polylines(corridor, [centers.round().astype(np.int32)], False, 1, max(2, round(4*radius)))
                mask[t] &= corridor.astype(bool)
            if eid in local_owners:
                mask |= local_owners[eid] & owner_masks[eid] & states[eid]['shown'].cpu().numpy()[:, None, None]
        elif entities[eid].get('observation_contract', {}).get('silhouette_mode') == 'partial' or (
                entities[eid].get('initialization', {}).get('representation') == 'two_hinge_human'):
            for t in np.flatnonzero(mask.any(axis=(1, 2))):
                own = [part for part in scene_parts(scene, t) if part['entity_id'] == eid]
                _, labels = render_parts(own, a['K'][t], a['c2w'][t], H, W)
                mask[t] &= labels >= 0
        if not mask.any():
            continue
        targets[eid] = sample_rays(mask, 96)

    def sample_entity(matrix, eid, frames, origin, directions, valid, selector=(None, None)):
        state = states[eid]
        part, faces = selector
        if state.get('spline'):
            if faces is None:
                faces = state['faces']
            alpha, depth = spline_joint.ray_hits(matrix[frames, 0], faces, origin, directions, scale*.005)
            shown = state['shown'][frames, None] & valid
            return alpha*shown, torch.where(shown, depth, torch.inf)
        indices = range(len(state['kinds'])) if part is None else [part]
        inv = torch.linalg.inv(matrix[frames][:, indices])
        alpha, depths = [], []
        for j, index in enumerate(indices):
            kind = state['kinds'][index]
            o = torch.einsum('nij,nsj->nsi', inv[:, j, :3, :3], origin) + inv[:, j, None, :3, 3]
            d = torch.einsum('nij,nsj->nsi', inv[:, j, :3, :3], directions)
            if kind == 'terrain':
                mesh = entities[eid]['parts'][index]
                # Static terrain is queried once for each fixed set of source rays.
                mesh_vertices = f(mesh['vertices']).expand(len(frames), -1, -1)
                mesh_faces = torch.as_tensor(mesh['faces'], device=device)
                _, depth = spline_joint.ray_hits(mesh_vertices, mesh_faces, o, d, scale*.005)
                hit = torch.isfinite(depth)
                coverage = hit.to(depth.dtype)
            else:
                coverage, depth, hit = soft_hit(o, d, kind, scale, return_hit=True)
            shown = states[eid]['shown'][frames, None] & valid
            alpha.append(coverage*shown)
            depths.append(torch.where(hit & shown, depth, torch.inf))
        return torch.stack(alpha).amax(0), torch.stack(depths).amin(0)

    sampled_pairs = {}
    for owner, target in targets.items():
        pairs = {}
        for other in entities:
            if other == owner or (owner not in adjustable and other not in adjustable):
                continue
            if other in adjustable:
                pairs[other] = None
            else:
                fixed_alpha, fixed_depth = sample_entity(initial[other], other, *target)
                if torch.isfinite(fixed_depth).any():
                    pairs[other] = (fixed_alpha.detach(), fixed_depth.detach())
        sampled_pairs[owner] = pairs

    def local_samples(allmat, rel, selectors, target):
        front, back = rel['subject'], rel['object']
        owner, other = [sample_entity(allmat[eid], eid, *target, selector=selector)
                        for eid, selector in zip((front, back), selectors)]
        return owner, other

    local_scene_layers = []
    for rel, selectors, target in local_targets:
        front, back = rel['subject'], rel['object']
        witnessed = (full_scene_occlusion and rel.get('require_overlap') and len(target[0]))
        layers = []
        if witnessed:
            context = [(eid, (None, None)) for eid in entities if eid not in (front, back)]
            if selectors[1] != (None, None):
                context.append((back, (None, None)))
            part, faces = selectors[0]
            if faces is not None:
                full = states[front]['faces']
                marked = (full[:, None] == faces[None]).all(-1).any(-1)
                if not marked.all():
                    context.append((front, (part, full[~marked])))
            elif part is not None and not states[front].get('spline'):
                context.extend((front, (index, None)) for index in range(len(states[front]['kinds']))
                               if index != part)
            for eid, selector in context:
                fixed = None
                if eid not in adjustable:
                    alpha, depth = sample_entity(initial[eid], eid, *target, selector=selector)
                    if not torch.isfinite(depth).any():
                        continue
                    fixed = (alpha.detach(), depth.detach())
                layers.append((eid, selector, fixed))
        local_scene_layers.append(layers)

    def track_error(matrix, state):
        frames = state['track_frames']
        positions = state['track_positions']
        centers = matrix[:, 0].reshape(n, -1, 4, 3).mean(2)
        lower, upper = positions.floor().long(), positions.ceil().long()
        points = torch.lerp(centers[frames, lower], centers[frames, upper],
                            (positions-lower)[:, None])
        camera_points = (camera[frames, :3, :3] @ points[:, :, None])[:, :, 0] + camera[frames, :3, 3]
        uv = (K[frames] @ camera_points[:, :, None])[:, :, 0]
        predicted = (uv[:, :2]/uv[:, 2:].clamp_min(1e-5) + .5)/f([W, H])
        return predicted-state['track_points']

    times = f(a.get('times_s', np.arange(n)))
    intervals = times.diff()
    if torch.any(intervals <= 0):
        raise ValueError('Frame timestamps must increase')
    def world_motion(mesh, shown, length):
        centers = mesh[:, 0].reshape(n, -1, 4, 3).mean(2)
        if n < 3:
            return centers.sum()*0
        velocity = centers.diff(dim=0) / intervals[:, None, None]
        acceleration = 2*velocity.diff(dim=0)/(intervals[1:]+intervals[:-1])[:, None, None]
        active = shown[2:] & shown[1:-1] & shown[:-2]
        # Acceleration in body lengths per second squared, averaged over visible triples.
        error = (acceleration/length).square().mean((1,2))
        return (error*active).sum()/active.sum().clamp_min(1)

    solid_pairs = set()
    clearance_frames = {}
    for relation, gate in relations:
        if relation['kind'] != 'occludes' or relation['basis'] != 'observed':
            continue
        front, back = relation['subject'], relation['object']
        for body, solid in ((front,back),(back,front)):
            spline = states[body].get('spline') and relation.get('source_regions')
            disjoint = relation.get('nonpenetrating') and 'root' in freedoms.get(body, [])
            if (spline or disjoint) and not states[body]['static'] and states[solid]['static']:
                pair = (body,solid)
                solid_pairs.add(pair)
                if disjoint and not spline:
                    clearance_frames[pair] = clearance_frames.get(pair, torch.zeros_like(gate)) | gate

    def clearance_error(geometry):
        losses = []
        for body, solid in sorted(solid_pairs):
            if states[body].get('spline'):
                sweep = geometry[body][:,0].reshape(n,-1,4,3)
                samples = torch.cat((sweep,(sweep+sweep.roll(1,2))/2,sweep.mean(2,keepdim=True)),2)
                samples = torch.cat((samples, (samples[:,1:]+samples[:,:-1])/2),1).flatten(1,2)
            else:
                points = vertices(geometry[body])
                samples = torch.cat((points,points.mean(2,keepdim=True)),2).flatten(1,2)
            # Face, edge and center samples on each section, including segment midpoints.
            shown = states[body]['shown'] & states[solid]['shown']
            shown = shown & clearance_frames.get((body, solid), shown)
            active = torch.cat((shown,shown[1:] & shown[:-1]))
            for j, kind in enumerate(states[solid]['kinds']):
                if kind not in ('box','cylinder','sphere','terrain'):
                    continue
                transform = geometry[solid][0,j]
                inverse = torch.linalg.inv(transform)
                local = samples @ inverse[:3,:3].T + inverse[:3,3]
                if kind == 'terrain':
                    evaluated = torch.cat((local, (local[:-1]+local[1:])/2))
                    signed_gap, overflow = terrain.surface_contact(evaluated, states[solid]['terrain'][j])
                    # In a height field the interior lies below the visible surface.
                    # Avoid treating positions outside its finite footprint as hits.
                    depth = (-signed_gap).clamp_min(0)*(overflow <= scale*1e-6)
                    unit = samples.std(dim=1).norm(dim=-1).median().detach().clamp_min(scale*.01)
                    losses.append((depth.amax(1)/unit).square()*active)
                    continue
                if kind == 'box':
                    depth = .5-local.abs().amax(-1)
                elif kind == 'cylinder':
                    depth = torch.minimum(.5-local[...,1].abs(), .5-local[...,[0,2]].norm(dim=-1))
                else:
                    depth = .5-local.norm(dim=-1)
                if body in corridor_specs:
                    losses.append(depth.clamp_min(0).amax(1).square()*shown)
                    continue
                if (body,solid) in passage_pairs:
                    swept_depth = passage_events.swept_segment_depth(local[:-1],local[1:],kind)
                else:
                    midpoint = (local[:-1]+local[1:])/2
                    if kind == 'box':
                        swept_depth = .5-midpoint.abs().amax(-1)
                    elif kind == 'cylinder':
                        swept_depth = torch.minimum(.5-midpoint[...,1].abs(), .5-midpoint[...,[0,2]].norm(dim=-1))
                    else:
                        swept_depth = .5-midpoint.norm(dim=-1)
                losses.append(torch.cat((depth,swept_depth)).clamp_min(0).amax(1).square()*active)
        if not losses:
            return next(iter(geometry.values())).sum()*0
        values = torch.stack(losses)
        return values.mean()+values.amax()

    def part_index(eid, name):
        for index, part in enumerate(entities[eid]['parts']):
            if part['id'] == name:
                return index
        raise ValueError(f'Unknown passage part {eid}/{name}')

    route_events = []
    passage_pairs = set()
    observed = (event for group in groups for phase in group['phases']
                for event in passage_events.observed_events(phase))
    for window, event in observed:
        subject, obstacle = event['subject'], event['object']
        if not states[obstacle]['static']:
            raise ValueError('Passage obstacle must be stationary')
        index = part_index(obstacle, event['object_part'])
        part = initial[obstacle][0,index]
        origin = part[:3,3].detach()
        assembly = states[obstacle]['root'][0, :3, :3]
        direction = assembly[:, 'xyz'.index(event['axis'][-1])]
        direction = direction-(direction@up)*up
        if direction.norm() < 1e-5:
            raise ValueError('Passage axis must lie along the support plane')
        direction = torch.nn.functional.normalize(direction,dim=0)
        if event['axis'].startswith('-'):
            direction = -direction
        lateral = torch.linalg.cross(up, direction)
        first, last = window
        near_sign = 1 if (camera_origins[first:last+1].mean(0)-origin)@lateral >= 0 else -1
        sign = {'near':near_sign, 'far':-near_sign, 'above':1, 'unknown':0}[event['side']]
        if event['side'] == 'above':
            lateral = up
        state = states[subject]
        if states[obstacle]['kinds'][index] not in ('box','cylinder','sphere'):
            raise ValueError('Passage obstacle part must have a volumetric primitive')
        radius = .5*(part[:3,:3].T @ lateral).norm().detach()
        if state.get('spline'):
            radius = radius + .5*state['section'][0 if event['side'] == 'above' else 1]
        span_axis = None
        if event.get('finite_span'):
            span_axis = part[:3,0] / (.5*part[:3,0].square().sum().clamp_min(1e-10))
        locations = []
        for item in event['crossings']:
            part_id = part_index(subject,item['part'])
            station = item.get('station')
            if 'landmark' in item:
                landmark = entities[subject].get('deformation', {}).get('landmarks', {}).get(item['landmark'])
                if landmark is None:
                    raise ValueError(f"Unknown passage landmark {subject}/{item['landmark']}")
                station = landmark['station']
            if bool(state.get('spline')) != (station is not None):
                raise ValueError('Only a continuous sweep uses a normalized station')
            first, last = item['frames']
            locations.append((part_id, station, f(item.get('anchor', [0,0,0])), first, last))
        route_events.append((event, origin, direction, lateral, radius.clamp_min(1e-5), sign, near_sign, locations, span_axis))
        solid_pairs.add((subject,obstacle))
        passage_pairs.add((subject,obstacle))

    def route_points(matrix, part, station, anchor):
        if station is None:
            return matrix[:,part,:3,:3] @ anchor + matrix[:,part,:3,3]
        rings = matrix[:,part].reshape(n,-1,4,3).mean(2)
        index = station*(rings.shape[1]-1)
        lower = int(index)
        return torch.lerp(rings[:,lower],rings[:,min(lower+1,rings.shape[1]-1)],index-lower)

    def route_error(geometry, reports=None):
        losses = []
        side_losses = []
        for event, origin, direction, lateral, radius, sign, near_sign, locations, span_axis in route_events:
            matrix = geometry[event['subject']]
            crossings = []
            estimates = []
            for (part, station, anchor, first, last), item in zip(locations,event['crossings']):
                points = route_points(matrix, part, station, anchor)[first:last+1]
                clearance = radius
                if span_axis is not None and station is None:
                    actor_part = matrix[first:last+1,part,:3,:3]
                    clearance = radius + .5*(actor_part.transpose(1,2)@up).norm(dim=1).median()
                progress, side = passage_events.passage_coordinates(points, origin, direction, lateral, clearance)
                if item.get('side_only'):
                    losses.append(torch.relu(1-sign*side[-1]).square())
                else:
                    loss, when = passage_events.crossing_terms(progress, side, first, sign)
                    if span_axis is not None:
                        loss = loss + finite_barrier.span_terms(progress,(points-origin)@span_axis)
                    losses.append(loss)
                    estimates.append(when)
                if reports is not None:
                    crossings.append(passage_events.crossing_report(progress, side, first, sign))
            if len(estimates)>1:
                losses.append(torch.relu(.15-torch.stack(estimates).diff()).square().mean())
            guide_reports = []
            for guide in event.get('path_sides', []):
                part, station, anchor, _, _ = locations[guide['crossing']]
                point = route_points(matrix, part, station, anchor)[guide['frame']]
                guide_origin = origin
                if 'object_part' in guide:
                    index = part_index(event['object'], guide['object_part'])
                    guide_origin = initial[event['object']][0,index,:3,3].detach()
                expected = near_sign if guide['side'] == 'near' else -near_sign
                signed_distance = (point-guide_origin) @ lateral * expected
                # A side guide describes the swept body, not just its
                # centerline. Require one full normalized clearance radius;
                # the previous half-radius allowance let the center satisfy
                # the guide while the section still overlapped the pole.
                side_losses.append(torch.relu(1.-signed_distance/radius).square())
                if reports is not None:
                    guide_reports.append(dict(**guide, signed_distance=float(signed_distance)))
            if reports is not None:
                reports.append(dict(event=event, crossings=crossings, path_sides=guide_reports))
        zero = next(iter(geometry.values())).sum()*0
        passage = torch.stack(losses).mean() if losses else zero
        guides = torch.stack(side_losses).amax() if side_losses else zero
        return passage + guides

    def corridor_error(reports=None):
        losses = []
        for eid in corridor_specs:
            state = states[eid]
            data = state['corridor']
            _, path, _, progress, length = corridor_controls(state)
            width = state['section'][1]*(state['section_change'].expand(2)[1]).exp()
            margin = data['radius']+width/2
            distances = route_corridor.polyline_distance_to_disks(path,data['disks']).amin(0)
            sided = (path[data['gate_samples'],1]-data['disks'][:,1])*data['signs']
            violations = torch.maximum(margin-distances,margin-sided)
            loss = torch.relu(violations/margin).square().mean()
            nearby = data['nearby_disks']
            if len(nearby):
                arc = torch.cat((path.new_zeros(1),path.diff(dim=0).norm(dim=-1).cumsum(0)))
                extent = torch.stack((progress[0]-length/2,progress[-1]+length/2))
                ends = route_corridor.interpolate_progress(extent.clamp_min(0).minimum(arc[-1]),arc,path)
                # Include partial endpoint segments so collision checks cover the
                # complete occupied path, including between sampled frames.
                occupied = (arc[1:-1] > extent[0]) & (arc[1:-1] < extent[1])
                swept = torch.cat((ends[:1], path[1:-1][occupied], ends[1:]))
                available = route_corridor.polyline_distance_to_disks(swept,nearby).amin(0)
                nearby_margin = data['nearby_radii']+width/2
                nearby_clearance = available-nearby_margin
                loss = loss + torch.relu(-nearby_clearance/nearby_margin).square().amax()
            losses.append(loss)
            if reports is not None:
                reports[eid] = dict(minimum_clearance=(distances-margin).tolist(),
                                    signed_side_clearance=(sided-margin).tolist(),
                                    parts=[gate['object_part'] for gate in corridor_specs[eid][1]['corridor']])
                if len(nearby):
                    reports[eid]['neighbor_clearance'] = dict(zip(data['nearby_ids'],
                                                                  nearby_clearance.tolist()))
        return torch.stack(losses).mean() if losses else up.new_zeros(())

    initial_ownership_loss = {}
    def objective(allmat):
        zero = next(iter(allmat.values())).sum()*0
        occupancy = zero; prior = zero; smooth = zero; relation_loss = zero; visibility = zero; depth_order = zero
        ownership_regression = zero; section_fit = zero; track_fit = zero; crop_fit = zero
        clipped_visibility = zero
        track_source_checks = []
        ray_source_checks = []
        witnessed_errors = []
        temporal = zero
        for eid in sorted(adjustable):
            uv = project(vertices(allmat[eid]))
            for frames, extent, axis, reverse, dimension in crop_targets.get(eid, ()):
                crop_fit = crop_fit + crop_projection_residual(uv[frames], extent, axis, reverse, dimension)
            for frames, gap, axis, reverse in uncropped_targets.get(eid, ()):
                coords = uv[frames, ..., axis].flatten(1)
                inward = 1.-coords if reverse else coords
                crop_fit = crop_fit + 4*torch.relu(gap-inward.amin(1)).square().mean()

            # Preserve every projected part envelope; human silhouette lacks arms.
            lo, hi = uv.min(-2).values, uv.max(-2).values
            target = initial_uv[eid]
            target_lo,target_hi=target.min(-2).values,target.max(-2).values
            # Normalize by each part's initial projected span, not the full
            # image. Otherwise a small/distant person's large relative size
            # change costs almost nothing beside a visibility term.
            span=(target_hi-target_lo).clamp_min(1/max(H,W)).detach()
            s = states[eid]
            shown = s['shown']
            projection_error = ((lo-target_lo)/span).square() + ((hi-target_hi)/span).square()
            if s.get('spline'):
                # Preserve the traced arc via the projected section centers,
                # allowing the section dimensions to vary in the shared fit.
                rings = uv[:, 0].reshape(n, -1, 4, 2)
                seed_rings = target[:, 0].reshape(n, -1, 4, 2)
                center_error = (rings.mean(2)-seed_rings.mean(2))/span
                projection_error = center_error.square()
                if eid in corridor_specs:
                    projection_error = projection_error*.12
                if len(s['track_frames']):
                    err = track_error(allmat[eid], s)
                    track_scale = span[s['track_frames'], 0].detach()
                    if eid in corridor_specs:
                        track_source_checks.append((err*f([W,H])).norm(dim=-1))
                    normalized_error = err if eid in corridor_specs else err/track_scale
                    if eid in corridor_specs:
                        normalized_error = normalized_error*5
                    track_fit = track_fit + torch.nn.functional.smooth_l1_loss(
                        normalized_error, torch.zeros_like(err), beta=.1)
                frames = s['width_frames']
                if len(frames):
                    measured = rings[frames, s['width_stations']]
                    across = (measured * f([W / H, 1.]) * s['width_normal'][:, None]).sum(-1)
                    observed = s['width_target']
                    section_fit = section_fit + ((across.amax(1)-across.amin(1)-observed)/observed).square().mean()
                prior = prior + s['section_change'].square().mean() + s['axial_depth'].square().mean()*.05
                length = s['reference_length'] or float(s['controls'].diff(dim=1).norm(dim=-1).sum(1).median())
                temporal = temporal + world_motion(allmat[eid], shown, max(length,1e-6))
            occupancy = occupancy + (projection_error.mean((1, 2))*shown).sum()/shown.sum().clamp_min(1)
            prior = prior + (s['basis'] @ s['delta']).square().mean() + .1*s['extent'].square().mean() + s['log_scale'].square()
            if s['tilt'].requires_grad:
                tilt = s['basis'] @ s['tilt']
                prior = prior + .15*tilt.square().mean()
                continuous = shown[:-2] & shown[1:-1] & shown[2:]
                smooth = smooth + (tilt.diff(n=2, dim=0).square().sum(-1)*continuous).sum()/continuous.sum().clamp_min(1)
            if shown.all() and len(s['delta']) > 2:
                smooth = smooth + torch.diff(s['delta'], n=2, dim=0).square().mean()
            elif n > 2:
                continuous = shown[:-2] & shown[1:-1] & shown[2:]
                acceleration = torch.diff(s['basis'] @ s['delta'], n=2, dim=0).square().mean(-1)
                smooth = smooth + (acceleration*continuous).sum()/continuous.sum().clamp_min(1)
        for owner, (frames, origin, directions, valid) in targets.items():
            pairs = sampled_pairs[owner]
            if owner not in adjustable and not pairs:
                continue
            owner_alpha, owner_depth = sample_entity(allmat[owner], owner, frames, origin, directions, valid)
            layers = [cached if cached is not None else sample_entity(allmat[other], other, frames, origin, directions, valid)
                      for other, cached in pairs.items()]
            ray_loss, nearest = visible_owner_residual(owner_alpha, owner_depth, layers, valid, scale)
            visibility = visibility + ray_loss
            baseline = initial_ownership_loss.setdefault(owner, ray_loss.detach())
            ownership_regression = ownership_regression + torch.relu(ray_loss-baseline)
            if owner in adjustable:
                # Keep an attraction to the source ray even behind a blocker.
                visibility = visibility + ((1-owner_alpha).square()*valid).sum()/valid.sum()
            depth_order = depth_order + ordinal_residual(owner_depth, nearest, valid, scale)
        local_visibility = zero
        local_order = zero
        bilateral = zero
        for (rel, selectors, target), context in zip(local_targets, local_scene_layers):
            if not len(target[0]):
                continue
            (alpha, depth), other = local_samples(allmat, rel, selectors, target)
            valid = target[-1]
            layers = [other, *(fixed if fixed is not None else sample_entity(allmat[eid], eid, *target, selector=selector)
                               for eid, selector, fixed in context)]
            loss, nearest = visible_owner_residual(alpha, depth, layers, valid, scale)
            local_visibility = local_visibility + loss
            endpoints = {rel['subject'], rel['object']}
            if endpoints.intersection(corridor_specs) or full_scene_occlusion and rel.get('require_overlap'):
                owner_hit = torch.isfinite(depth)
                other_hit = torch.isfinite(other[1])
                broken = ~owner_hit | (depth > nearest + scale * 1e-6)
                if rel.get('require_overlap'):
                    broken = broken | ~other_hit
                ray_error = (broken & valid).sum(-1)/valid.sum(-1).clamp_min(1)
                ray_source_checks.append(ray_error)
                if rel.get('require_overlap'):
                    witnessed_errors.append(ray_error.detach().amax())
            if rel.get('require_overlap'):
                bilateral = bilateral + (((1-alpha).square()+(1-other[0]).square())*valid).sum()/valid.sum()
            local_scale = min((float(states[eid]['section'].mean()) for eid in
                               (rel['subject'], rel['object']) if states[eid].get('spline')), default=scale)
            local_order = local_order + ordinal_residual(depth, other[1], valid, local_scale)
            if context:
                local_order = local_order + ordinal_residual(depth, nearest, valid, local_scale)
        if local_targets:
            local_visibility = local_visibility / len(local_targets)
            local_order = local_order / len(local_targets)
        for front, back, target in clipped_targets:
            alpha, depth = sample_entity(allmat[back], back, *target)
            blocker = sample_entity(allmat[front], front, *target)
            lost, _ = visible_owner_residual(alpha, depth, [blocker], target[-1], scale)
            clipped_visibility = clipped_visibility + (1-lost)
        for rel, gate in relations:
            kind = rel['kind'];eid = rel['subject']
            if kind == 'above':
                bottom = (vertices(allmat[eid])*up).sum(-1).amin((1, 2))
                top = (vertices(allmat[rel['object']])*up).sum(-1).amax((1, 2))
                # Above/on is an inequality, never exact support or hidden hand contact.
                gap = torch.relu((top-bottom)/scale)
                active = gate & states[eid]['shown'] & states[rel['object']]['shown']
                relation_loss = relation_loss + (gap.square()*active).sum()/active.sum().clamp_min(1)
        support = zero
        contact_projection = zero
        for subject, part_id, anchor, frames, contact_uv, obj, j, layout_plane, patch in source_contacts:
            part = allmat[subject][frames, part_id]
            points = support_anchor_points(part, anchor, states[subject].get('spline'))
            if patch:
                surfaces = allmat[obj][frames, j]
                axes = surfaces[:, :3, :3]
                delta = points - surfaces[:, None, :3, 3]
                unit = part[:, :3, 1].norm(dim=-1)[:, None].detach().clamp_min(1e-6)
                if j in states[obj]['terrain']:
                    gap, overflow = terrain.surface_contact(delta @ axes, states[obj]['terrain'][j])
                else:
                    sizes = axes.norm(dim=1)
                    local = delta @ (axes / sizes[:, None])
                    normal = 2 if layout_plane else 1
                    tangent = [i for i in (0, 1, 2) if i != normal]
                    gap = local[..., normal] - sizes[:, normal, None] / 2
                    overflow = (local[..., tangent].abs() - sizes[:, None, tangent] / 2).clamp_min(0).amax(-1)
                xyz = points @ camera[frames, :3, :3].transpose(1, 2) + camera[frames, None, :3, 3]
                pixels = xyz @ K[frames].transpose(1, 2)
                xy = pixels[..., :2] / pixels[..., 2:].clamp_min(1e-5) + .5
                error = (xy - contact_uv[:, None] * f([W, H])).norm(dim=-1)
                tolerance = max(3., CONTACT_IMAGE_TOLERANCE * min(W, H))
                score = contact_cost(gap / unit, overflow / unit, error / tolerance)
                score = score.masked_fill(xyz[..., 2] <= 1e-5, torch.inf)
                chosen = score.argmin(dim=1, keepdim=True)
                image_error = error.gather(1, chosen)[:, 0] / min(W, H)
                support = support + 3. * ((gap / unit).gather(1, chosen).square()
                                         + (overflow / unit).gather(1, chosen).square()).mean()
            else:
                uv = project_world_points(points[:, 0], camera[frames], K[frames], f([W, H]))
                image_error = ((uv-contact_uv)*f([W, H])).norm(dim=-1)/min(W,H)
            contact_projection = contact_projection + torch.nn.functional.smooth_l1_loss(
                image_error, torch.zeros_like(image_error), beta=CONTACT_IMAGE_TOLERANCE) * CONTACT_IMAGE_TOLERANCE
        for subject, i, anchors, obj, j, gate, multi, layout_plane, follow, basis, patch_frames in supports:
            active = gate & states[subject]['shown'] & states[obj]['shown']
            if not active.any():
                continue
            part = allmat[subject][active, i]
            spline = states[subject].get('spline')
            world = support_anchor_points(part, anchors, spline)
            hull_vertices = part if spline else vertices(part[:, None])[:, 0]
            surface = allmat[obj][active, j]
            mesh_support = j in states[obj]['terrain']
            if layout_plane:
                # Layout slabs use local Z as normal. The legacy support API uses Y.
                surface = surface[..., [0, 2, 1, 3]]
            if follow:
                tangent = [0, 1] if mesh_support else [0, 2]
                local_track = surface_local(world, surface)[..., tangent]
                relative_motion = local_track - local_track.mean(dim=0)
                tangent_size = surface[:, :3, tangent].norm(dim=1)
                if part.shape[-1] == 4:
                    unit = part[:, :3, :3].norm(dim=1).amax(dim=-1).detach()
                else:
                    unit = part.std(dim=1).norm(dim=-1).detach()
                relative_motion = relative_motion*tangent_size[:, None]/unit[:, None, None].clamp_min(scale*.01)
                support = support + 8*relative_motion.square().mean()
            if mesh_support:
                points = torch.cat([world, hull_vertices], dim=1)
                local = (points-surface[:, None, :3, 3]) @ surface[:, :3, :3]
                gap, overflow = terrain.surface_contact(local, states[obj]['terrain'][j])
                contact_count = world.shape[1]
                # Normalize by the supported part rather than the entire scene.
                unit = part[:, :3, 1].norm(dim=-1).median().detach().clamp_min(scale*.01) if part.shape[-1] == 4 else scale*.05
                # Occluded contacts inform placement but are weaker evidence than
                # visible surface order and measured wheel-to-surface contact.
                contact_weight = 3. if basis == 'observed' else 1.
                point_frames = ~patch_frames[active]
                contact_error = ((gap[:, :contact_count]/unit).square()
                                 + (overflow[:, :contact_count]/unit).square())
                support = support + contact_weight*(contact_error.mean(1)*point_frames).sum()/point_frames.sum().clamp_min(1)
                inside = overflow[:, contact_count:] <= 1e-6*scale
                penetration = gap[:, contact_count:].clamp_max(0)/unit
                support = support + (penetration.square()*inside).mean()
                continue
            contact = support_residual(world, surface)
            point_frames = ~patch_frames[active]
            support = support + (contact.square().flatten(1).mean(1)*point_frames).sum()/point_frames.sum().clamp_min(1)
            if multi:
                hull = support_residual(hull_vertices, surface)
                inside = (hull[..., :2] == 0).all(-1)
                support = support + (hull[..., 2].clamp_max(0).square()*inside).mean()
        traversal = zero
        for eid, _, idx, target, passage, root_is_support_point in traversal_fit:
            state = states[eid]
            delta = (state['basis'] @ state['delta'] * scale)[idx]
            # Keep the displacement near the source-grounded passage seed.
            traversal = traversal + (delta/passage['width']).square().mean()
            if root_is_support_point and passage.get('height') is not None:
                root = fitted_root(state, state['delta'], state['log_scale'], state['tilt'])[idx, :3, 3]
                height = (root-f(passage['origin'])) @ f(passage['up']) / passage['width']
                weight = (1.-f(abs(target)/passage['width'])).clamp_min(0.)
                traversal = traversal + (weight*torch.relu(.015-height).square()).sum()/weight.sum().clamp_min(1.)
        foreground_loss = zero
        for rel, active, basis, side in wall_constraints:
            gap = wall_clearance(allmat, rel, basis, side)[active]/scale
            # Keep a gradient for shallow interpenetration at the boundary.
            error = torch.relu(.01-gap).square() + .35*torch.relu(-gap)
            foreground_loss = foreground_loss + error.mean() + error.amax()
        clearance = clearance_error(allmat)
        route = route_error(allmat)
        corridor = corridor_error() if use_corridor else zero
        total = (8*route + 8*bilateral + 6*clearance + 24*corridor + .02*temporal
                 + 25*occupancy + 2*visibility + 4*ownership_regression + 10*depth_order + 10*relation_loss
                 + 2*local_visibility + 10*local_order + 4*section_fit + 20*track_fit + 10*support
                 + 25*contact_projection + 10*traversal + 40*foreground_loss + 35*crop_fit + 8*clipped_visibility + .1*prior + .2*smooth)
        return total, dict(occupancy=occupancy, visible_source=visibility, depth_order=depth_order,
                           ownership_regression=ownership_regression, section_fit=section_fit, track_fit=track_fit, final_acceleration=temporal, solid_clearance=clearance, corridor=corridor, route=route, bilateral_overlap=bilateral, above=relation_loss, support=support,
                           contact_projection=contact_projection, local_visibility=local_visibility, local_depth_order=local_order,
                           traversal=traversal, foreground=foreground_loss, continuous_crop=crop_fit,
                           clipped_visibility=clipped_visibility,
                           prior=prior, smooth=smooth), track_source_checks + ray_source_checks, witnessed_errors

    # Initialize bounded root offsets from source-labelled local depth order.
    # All projection priors and adjustment limits stay bound to the input scene.
    with torch.no_grad():
        use_corridor = False
        _, _, source_baseline, _ = objective(initial)
        source_baseline = [item.detach() for item in source_baseline]
        use_corridor = True
        bounds = {}
        for rel, selectors, target in local_targets:
            frames, _, _, valid = target
            if not len(frames):
                continue
            front, back = rel['subject'], rel['object']
            (_, z_front), (_, z_back) = local_samples(initial, rel, selectors, target)
            for moving, fixed, sign in ((front, back, -1), (back, front, 1)):
                state = states[moving]
                if not (state.get('spline') and moving not in corridor_specs and 'root' in freedoms.get(moving, [])
                        and states[fixed]['static']):
                    continue
                fixed_z = z_back if sign == -1 else z_front
                moving_z = z_front if sign == -1 else z_back
                for j, frame in enumerate(frames.tolist()):
                    supported = valid[j] & torch.isfinite(fixed_z[j])
                    if not supported.any():
                        continue
                    both = supported & torch.isfinite(moving_z[j])
                    seed_z = camera[frame, 2, :3] @ state['root'][frame, :3, 3] + camera[frame, 2, 3]
                    gap = (fixed_z[j,both]-moving_z[j,both]).median() if both.any() else fixed_z[j,supported].median()-seed_z
                    padding = state['section'].mean()
                    value = float(gap+sign*padding)
                    limits = bounds.setdefault(moving, {}).setdefault(frame, [-np.inf,np.inf])
                    if sign == -1:
                        limits[1] = min(limits[1],value)
                    else:
                        limits[0] = max(limits[0],value)
        for eid, evidence in bounds.items():
            state = states[eid]
            sample_times = times.cpu().numpy()
            desired = np.zeros(n)
            for span in visible_spans(state['shown'].cpu().numpy()):
                keys = sorted(t for t in evidence if span.start <= t < span.stop)
                if keys:
                    shifts = [np.clip(0., *evidence[t]) if evidence[t][0] <= evidence[t][1]
                              else np.mean(evidence[t]) for t in keys]
                    desired[span] = np.interp(sample_times[span], sample_times[keys], shifts)
            ray = state['root'][:,:3,3]-camera_origins
            ray = ray / (camera[:,2,:3]*ray).sum(-1,keepdim=True).clamp_min(1e-5)
            offsets = f(desired)[:,None]*ray/scale
            state['delta'].copy_(torch.linalg.pinv(state['basis']) @ offsets)
            state['delta'].clamp_(-.25,.25)

    if route_events and not corridor_specs:
        # Spend a bounded portion of the existing solve budget getting the
        # root and axis into the observed passage before refining silhouettes.
        initial_parameters = [value.detach().clone() for value in parameters]
        initializer = torch.optim.Adam(parameters, lr=.01)
        with torch.no_grad():
            seed_score = float(objective(matrices())[0])
        for _ in range(min(20, steps//5)):
            initializer.zero_grad()
            geometry = matrices()
            cost = route_error(geometry) + clearance_error(geometry) + 3*corridor_error()
            cost.backward()
            initializer.step()
            with torch.no_grad():
                for state in states.values():
                    state['delta'].clamp_(-.25,.25)
                    state['log_scale'].clamp_(-.7,.35)
                    if state.get('spline'):
                        state['axial_depth'].clamp_(-2.,2.)
                        state['section_change'].clamp_(-.5,.7)
        with torch.no_grad():
            if float(objective(matrices())[0]) > seed_score:
                for value, original in zip(parameters,initial_parameters):
                    value.copy_(original)
    optimizer = torch.optim.Adam(parameters, lr=.01)
    parameter_names = ('delta','extent','log_scale','tilt')
    spline_names = ('axial_depth','section_change')
    history = []
    best = None
    best_loss = float('inf')
    best_key = (True, True, float('inf'), True, float('inf'), float('inf'))
    best_source = []
    best_path = {}
    fit_steps = steps - (min(20, steps//5) if route_events and not corridor_specs else 0)
    track_checks = sum(len(states[eid]['track_frames']) > 0 for eid in corridor_specs)
    for step in range(fit_steps+1):
        optimizer.zero_grad()
        allmat = matrices();loss, pieces, checks, witnesses = objective(allmat)
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite interaction objective')
        value = float(loss.detach())
        report_checks = [check.detach() for check in checks]
        over = [(check - baseline).clamp_min(0) for check, baseline in zip(report_checks,source_baseline)]
        # Protect observed ray ownership separately from geometry losses. If no
        # checkpoint preserves all evidence, keep the smallest regression for review.
        # Track comparisons are in pixels with a one-pixel quantization tolerance.
        track_violation = sum(
            float((item-1.).clamp_min(0).mean())/max(H,W) for item in over[:track_checks])
        ray_violation = sum(float(item.sum()) for item in over[track_checks:])
        violation = track_violation + ray_violation
        # Use evidence that directly establishes the route before comparing
        # approximations to the initial track of other body regions.
        errors = [float(item) for item in witnesses]
        decisive_error = sum(errors) if full_scene_occlusion else max(errors, default=0.)
        collision = float(pieces['corridor'].detach())
        key = (violation > 0, decisive_error > 0, decisive_error,
               collision > 1e-8, violation + collision, value)
        if key < best_key:
            best_key = key
            best_loss = value
            best_source = [item.tolist() for item in report_checks]
            best = {eid: {name: s[name].detach().clone()
                         for name in parameter_names + (spline_names if s.get('spline') else ())}
                    for eid, s in states.items()}
            best_path = {eid: {k: states[eid]['corridor'][k].detach().clone()
                               for k in ('pace','shape','lift','length')}
                         for eid in corridor_specs}
        if step % 20 == 0 or step == fit_steps:
            history.append(dict(step=step, loss=value, **{k:float(v.detach()) for k,v in pieces.items()}))
        if step == fit_steps:
            break
        loss.backward();optimizer.step()
        with torch.no_grad():
            for s in states.values():
                # Shared representation limits, not per-case quality thresholds.
                s['delta'].clamp_(-.25, .25);s['extent'].clamp_(-.35, .35);s['log_scale'].clamp_(-.7, .35)
                s['tilt'].clamp_(-.45, .45)
                if s.get('spline'):
                    s['axial_depth'].clamp_(-2., 2.)
                    s['section_change'].clamp_(-.5, .7)
    with torch.no_grad():
        for eid, values in best_path.items():
            for name, value in values.items():
                states[eid]['corridor'][name].copy_(value)
    result = copy.deepcopy(scene)
    changes = {}
    for e in result['entities']:
        eid = e['id'];s = states[eid]
        if eid not in adjustable:
            continue
        delta, extent, log_scale, tilt = (best[eid][name] for name in parameter_names)
        root = fitted_root(s, delta, log_scale, tilt).detach().cpu().numpy()
        movement = root[:, :3, 3] - s['root'][:, :3, 3].detach().cpu().numpy()
        s['size_factor'] *= float(log_scale.exp())
        e['entity_to_world'] = (root[:1] if s['static'] else root).tolist()
        if s['size_factor'] != 1.:
            for part in e['parts']:
                matrix = np.asarray(part['canonical_to_entity'])
                matrix[:3] *= s['size_factor']
                part['canonical_to_entity'] = matrix.tolist()
            if e['motion'] == 'deformable' and not s.get('spline'):
                deformed = e['deformation']
                local = np.asarray(deformed['part_to_entity'])
                local[:, :, :3] *= s['size_factor']
                deformed['part_to_entity'] = local.tolist()
                if 'body_height' in deformed:
                    deformed['body_height'] *= s['size_factor']
        factor = torch.exp(extent).cpu().numpy()
        if 'box_extent' in freedoms[eid]:
            part = np.asarray(e['parts'][0]['canonical_to_entity']);part[:3, :3] *= factor[None]
            e['parts'][0]['canonical_to_entity'] = part.tolist()
        changes[eid] = dict(max_root_displacement=float(np.linalg.norm(movement, axis=-1).max()), extent_factors=factor.tolist(), shared_scale=float(log_scale.exp()))
        if s.get('spline'):
            controls, section = spline_shape(s, best[eid]['axial_depth'], best[eid]['section_change'], log_scale)
            if eid in best_path:
                world, _, path, progress, length = corridor_controls(s)
                world = world.detach()
                e['deformation']['route'] = dict(
                    points=path.detach().tolist(), progress=progress.detach().tolist(),
                    times_s=np.asarray(a.get('times_s',np.arange(n)),float).tolist(),
                    length=float(length.detach()), station_sign=s['corridor']['station_sign'])
                root[:,:3,3] = world[:,world.shape[1]//2].cpu().numpy()
                e['entity_to_world'] = root.tolist()
                local_rotation = f(root[:,:3,:3])
                controls = (world-f(root[:,None,:3,3])) @ local_rotation
                e['deformation']['section_reference'] = (up.expand(n,1,3) @ local_rotation)[:,0].cpu().tolist()
                changes[eid]['reference_length_before'] = s['reference_length']
                changes[eid]['max_root_displacement'] = float(
                    np.linalg.norm(root[:,:3,3]-s['root'][:,:3,3].cpu().numpy(),axis=-1).max())
                e['deformation']['reference_length'] = float(
                    s['reference_length']*best_path[eid]['length'].clamp(-.4,.85).exp())
                changes[eid]['reference_length_after'] = e['deformation']['reference_length']
            e['deformation'].update(controls=controls.cpu().tolist(), joint_sweep=True)
            if s['rectangular']:
                e['deformation']['section_size'] = section.cpu().tolist()
            else:
                e['deformation']['side'] = float(section[0])
            changes[eid]['section_size_before'] = s['section'].cpu().tolist()
            changes[eid]['section_size_after'] = section.cpu().tolist()
            changes[eid]['max_local_depth_change'] = float(
                spline_offset(s, best[eid]['axial_depth']).norm(dim=-1).max())
    result['interaction_refinement'] = dict(hypotheses=reference(interaction_path), input_scene=reference(scene_path),
        scope='Source ray visibility with whole-part image priors and nearest-surface depth order', automatic_acceptance=False)
    passage_reports = []
    for eid, name, idx, target, passage, _ in traversal_fit:
        entity = next(e for e in result['entities'] if e['id'] == eid)
        relative = (np.asarray(entity['entity_to_world'])[idx,:3,3]-passage['origin'])/passage['width']
        passage_reports.append(dict(entity=eid, passage=name, frames=idx.tolist(),
                                    signed_distance=(relative@passage['inward']).tolist(),
                                    lateral_offset=(relative@passage['right']).tolist(),
                                    target_distance=(target/passage['width']).tolist()))
    with torch.no_grad():
        for eid, values in best.items():
            for name, value in values.items():
                states[eid][name].copy_(value)
        fitted = matrices()
        for eid in sorted(adjustable):
            state = states[eid]
            if state.get('spline') and len(state['track_frames']):
                changes[eid]['track_error_px'] = {
                    name: (track_error(value[eid], state)*f([W, H])).norm(dim=1).mean().item()
                    for name, value in [('before', initial), ('after', fitted)]
                }
        corridor_report = {}
        corridor_error(corridor_report)
        route_reports = {'before': [], 'after': []}
        route_error(initial, route_reports['before'])
        route_error(fitted, route_reports['after'])
        local_reports = []
        for rel, selectors, target in local_targets:
            frames, _, _, valid = target
            row = {key: rel[key] for key in ('subject', 'object', 'subject_part', 'object_part',
                                            'subject_span', 'object_span', 'subject_landmark', 'object_landmark', 'evidence_frames', 'require_overlap') if key in rel}
            row['sampled_frames'] = frames.tolist()
            for name, geometry in [('before', initial), ('after', fitted)]:
                if not len(frames):
                    row[name] = []
                    continue
                (_, depth), (_, other_depth) = local_samples(geometry, rel, selectors, target)
                owner = torch.isfinite(depth) & valid
                back = torch.isfinite(other_depth) & valid
                overlap = owner & back
                nearest = torch.stack([
                    sample_entity(matrix, eid, *target)[1] for eid, matrix in geometry.items()
                ]).amin(0)
                row[name] = [
                    dict(frame=t, rays=count, owner_hit=hit, object_hit=back_hit, pair_overlap=both, wrong_order=wrong,
                         visible_in_scene=visible)
                    for t, count, hit, back_hit, both, wrong, visible in zip(
                        frames.tolist(), valid.sum(-1).tolist(), owner.sum(-1).tolist(), back.sum(-1).tolist(),
                        overlap.sum(-1).tolist(), (overlap & (depth > other_depth)).sum(-1).tolist(),
                        (owner & (depth <= nearest+scale*1e-6)).sum(-1).tolist())]
            local_reports.append(row)
        foreground_reports = [
            dict(subject=rel['subject'], object=rel['object'], frames=torch.where(active)[0].tolist(),
                 evidence_frames=rel['evidence_frames'],
                 minimum_clearance_before=float(wall_clearance(initial, rel, basis, side)[active].min()),
                 minimum_clearance_after=float(wall_clearance(fitted, rel, basis, side)[active].min()),
                 penetration_frames=torch.where(active & (wall_clearance(fitted, rel, basis, side)<0))[0].tolist())
            for rel, active, basis, side in wall_constraints
        ]
    validate_scene(result, n)
    write_json(p/'scene.json', result)
    write_json(p/'report.json', dict(hypotheses=reference(interaction_path), input_scene=reference(scene_path),
        producer=reference(__file__), output_scene=reference(p/'scene.json'), steps=steps, seconds=time.monotonic()-start,
        history=history, changes=changes, best_loss=best_loss, passages=passage_reports, foreground=foreground_reports,
        visibility_subjects=sorted(targets), local_occlusion=local_reports, passage_events=route_reports,
        clipped_visibility=[dict(front=front, back=back, frames=target[0].tolist(),
                                 rays=target[-1].sum(-1).tolist())
                            for front, back, target in clipped_targets],
        corridors=corridor_report, source_preservation=dict(
            status=('preserved' if not best_key[0] else 'regression') if source_baseline else 'not_applicable',
            track_entity_order=[eid for eid in sorted(corridor_specs) if len(states[eid]['track_frames'])],
            local_relation_order=[dict(subject=rel['subject'], object=rel['object'], frames=target[0].tolist())
                                  for rel,_,target in local_targets if len(target[0]) and
                                  ({rel['subject'], rel['object']}.intersection(corridor_specs)
                                   or full_scene_occlusion and rel.get('require_overlap'))],
            baseline=[item.tolist() for item in source_baseline], candidate=best_source),
        weights=dict(whole_part_relative_projection=25, source_visibility=2, ownership_regression=4,
                     ray_depth_order=10, local_source_visibility=2, local_ray_depth_order=10, passage=8, bilateral_overlap=8, swept_clearance=6, section_fit=4, foreground=40, above=10, support=10, minimum_change=.1, temporal=.2, world_acceleration=.02, corridor=24),
        scope='Agent relations remain hypotheses; fixed visible source pixels; part-relative projection prior preserves small/distant objects; no contact/ownership event inferred from omitted arms',
        full_scene_occlusion=full_scene_occlusion, metrics_role='advisory_only', automatic_acceptance=False))
    return p/'scene.json'


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--scene', required=True);ap.add_argument('--interactions', required=True)
    ap.add_argument('--recipe', required=True);ap.add_argument('--source-video', required=True)
    ap.add_argument('--out', required=True);ap.add_argument('--steps', type=int, default=160);ap.add_argument('--device', default='cuda')
    args=ap.parse_args()
    refine(args.scene,args.interactions,args.recipe,args.source_video,args.out,args.steps,args.device)
