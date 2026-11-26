"""Replay reviewed events on the exact scene given to the renderer."""
from functools import lru_cache

import cv2
import numpy as np
import torch

from .continuous_crop import EDGES, projected_edges, visible_crop
from .finite_barrier import annotate_span, sampled_penetration
from .interaction_refinement import CONTACT_IMAGE_TOLERANCE
from .geometry import part_mesh, render_parts, scene_parts
from .passage_events import crossing_report, observed_events
from .physical_audit import bound, box_overlap
from .scene import load_observations, load_scene
from .storage import reference, verify, write_json
from .structure_refinement import polygon_mask
from .visibility_transition import SIDES, interval


def visible_box_match(mask, source_box):
    """Validate the position and extent of a source-visible fragment."""
    pixels = np.argwhere(mask)
    if source_box is None:
        return not len(pixels)
    if not len(pixels):
        return False
    h, w = mask.shape
    dimensions = np.array([w,h])
    lo, hi = pixels[:, ::-1].min(axis=0), pixels[:, ::-1].max(axis=0)+1
    source = np.asarray(source_box).reshape(2,2)*dimensions
    tolerance = np.maximum(2., .2*(source[1]-source[0]))
    return bool(np.all(abs(np.array([lo,hi])-source) <= tolerance))


def surface_contact_check(actor, surface, anchors, *, layout_plane=False, spline=False, triangles=None,
                          source=None, patch=None):
    """Audit the same physical anchor and finite surface used during fitting."""
    anchors = np.asarray(anchors)
    search = patch is not None and source is not None and actor['kind'] == 'box' and len(anchors) == 1
    if search:
        from .contact_geometry import sampled_patch
        anchors = sampled_patch(anchors[0], patch)
    if actor['kind'] == 'cage' and spline:
        rings = np.asarray(actor['vertices']).reshape(-1,4,3)
        indices = np.rint((anchors[:,0]+.5)*(len(rings)-1)).astype(int)
        sections = rings[indices]
        vertical = sections[:,1]-sections[:,0]
        across = sections[:,0]-sections[:,3]
        points = sections.mean(1)+anchors[:,1,None]*vertical+anchors[:,2,None]*across
        unit = np.median(np.linalg.norm(vertical,axis=1))
    elif actor['kind'] not in ('cage', 'terrain'):
        matrix = np.asarray(actor['canonical_to_world'])
        points = anchors@matrix[:3,:3].T+matrix[:3,3]
        unit = np.linalg.norm(matrix[:3,1])
    else:
        return dict(matches=False, reason='unsupported_contact_anchor')
    if unit <= 1e-8:
        return dict(matches=False, reason='degenerate_contact_anchor')
    matrix = np.asarray(surface['canonical_to_world'])
    axes = matrix[:3,:3]
    if triangles is not None:
        from .terrain import surface_contact
        local = (points-matrix[:3,3])@axes
        gap, overflow = [value.numpy() for value in surface_contact(torch.as_tensor(local), triangles)]
    elif surface['kind'] in ('box','plane'):
        sizes = np.linalg.norm(axes,axis=0)
        local = (points-matrix[:3,3])@(axes/sizes)
        normal = 2 if layout_plane else 1
        tangent = [i for i in (0,1,2) if i != normal]
        gap = local[:,normal]-sizes[normal]/2
        overflow = np.maximum(abs(local[:,tangent])-sizes[tangent]/2,0).max(1)
    else:
        return dict(matches=False, reason='unsupported_contact_surface')
    gap, overflow = gap / unit, overflow / unit
    result = {}
    distance = None
    tolerance = None
    if source is not None:
        uv, camera, intrinsics, image_wh = source
        xyz = (points - camera[:3, 3]) @ camera[:3, :3]
        pixels = xyz @ intrinsics.T
        pixel = pixels[:, :2] / np.maximum(pixels[:, 2:], 1e-5) + .5
        distances = np.linalg.norm(pixel - uv * image_wh, axis=1)
        distances[xyz[:, 2] <= 1e-5] = np.inf
        tolerance = max(3., CONTACT_IMAGE_TOLERANCE * min(image_wh))
        index = 0
        if search:
            from .contact_geometry import contact_cost
            index = int(np.argmin(contact_cost(gap, overflow, distances / tolerance)))
            result['selected_contact_anchor'] = anchors[index].tolist()
            gap, overflow = gap[index:index+1], overflow[index:index+1]
        if np.isfinite(distances[index]):
            distance = float(distances[index])
            result.update(source_contact_error_px=distance, source_contact_tolerance_px=tolerance,
                          projected_contact_uv=(pixel[index] / image_wh).tolist(), source_contact_uv=uv)
        else:
            result['reason'] = 'contact_behind_camera'
    physical = np.all(abs(gap) <= .08) and np.all(overflow <= .03)
    result.update(matches=bool(physical and (source is None or distance is not None and distance <= tolerance)),
                  normal_gap_relative=gap.tolist(), surface_overflow_relative=overflow.tolist())
    return result


def review(scene_path, groups, spatial, out, width=160, measure_occupancy=False):
    scene, _, bundle = load_scene(scene_path)
    entities = {entity['id']: entity for entity in scene['entities']}
    n, h, w = bundle['depth'].shape
    height = round(width*h/w)
    shape = (height, width)
    transform = np.array([[width/w, 0, (width/w-1)/2],
                          [0, height/h, (height/h-1)/2], [0, 0, 1]])
    K = transform @ bundle['K']
    up = np.asarray(scene['ground_normal'], dtype=float)
    up /= np.linalg.norm(up)

    @lru_cache(maxsize=128)
    def parts(t, eid=None):
        return [part for part in scene_parts(scene, t) if eid is None or part['entity_id'] == eid]

    def selected(t, eid, name=None, span=None, landmark=None):
        items = parts(t, eid)
        entity = entities[eid]
        if landmark:
            span = entity['deformation']['landmarks'][landmark]['span']
        if name:
            names = [item['id'] for item in entity['parts']]
            if any('component' in item for item in items):
                items = [item for item in items if item.get('component') == name]
            elif name in names:
                index = names.index(name)
                items = items[index:index+1]
        if span and items and items[0]['kind'] == 'cage':
            item = items[0]
            rings = len(item['vertices'])//4
            faces = np.asarray(item['faces'])
            low = (faces//4).min(1)/(rings-1)
            high = (faces//4).max(1)/(rings-1)
            included = ((high > span[0]) & (low < span[1])) | (
                (low == high) & (low >= span[0]) & (low <= span[1]))
            return [dict(item, faces=faces[included])]
        return items

    def depth(t, items):
        return render_parts(items, K[t], bundle['c2w'][t], *shape)[0]

    @lru_cache(maxsize=16)
    def terrain_triangles(eid, part_name):
        from .terrain import contact_triangles
        part = next((p for p in entities[eid]['parts'] if p['id'] == part_name), None)
        if part is None or part['kind'] != 'terrain':
            return None
        return contact_triangles(torch.as_tensor(part['vertices'], dtype=torch.float64),
                                 torch.as_tensor(part['faces'], dtype=torch.long))


    @lru_cache(maxsize=32)
    def rendered(t):
        return render_parts(parts(t), K[t], bundle['c2w'][t], *shape)

    @lru_cache(maxsize=32)
    def visible(t):
        _, labels = rendered(t)
        return {eid: np.isin(labels, [i for i, part in enumerate(parts(t))
                                      if part['entity_id'] == eid]) for eid in entities}

    def crossing(window, event):
        subject, obstacle = event['subject'], event['object']
        obstacle_entity = entities[obstacle]
        part = next(p for p in obstacle_entity['parts'] if p['id'] == event['object_part'])
        assembly = np.asarray(obstacle_entity['entity_to_world'][0])
        matrix = assembly @ np.asarray(part['canonical_to_entity'])
        origin = matrix[:3, 3]
        forward = assembly[:3, 'xyz'.index(event['axis'][-1])].copy()
        forward -= (forward@up)*up
        forward /= np.linalg.norm(forward)
        if event['axis'].startswith('-'):
            forward *= -1
        lateral = np.cross(up, forward)
        first, last = window
        near = 1 if (bundle['c2w'][first:last+1, :3, 3].mean(0)-origin)@lateral >= 0 else -1
        sign = {'near':near, 'far':-near, 'above':1, 'unknown':0}[event['side']]
        if event['side'] == 'above':
            lateral = up
        state = entities[subject].get('deformation', {})
        result = []
        for location in event['crossings']:
            first, last = location['frames']
            points, bottom_samples = [], []
            for t in range(first, last+1):
                items = selected(t, subject, location['part'])
                if not items:
                    points.append(np.full(3, np.nan))
                    bottom_samples.append(np.nan)
                    continue
                p = items[0]
                if p['kind'] == 'cage':
                    sections = np.asarray(p['vertices']).reshape(-1, 4, 3)
                    rings = sections.mean(1)
                    station = location.get('station')
                    if station is None:
                        station = entities[subject]['deformation']['landmarks'][location['landmark']]['station']
                    index = station*(len(rings)-1)
                    low = int(index)
                    high = min(low+1,len(rings)-1)
                    section = sections[low] + (index-low)*(sections[high]-sections[low])
                    position = section.mean(0)
                    bottom_samples.append(float((section@up).min()))
                else:
                    position = (np.asarray(p['canonical_to_world']) @
                                [*location.get('anchor', [0,0,0]), 1])[:3]
                    if event.get('finite_span'):
                        vertices = part_mesh(p)[0]
                        bottom_samples.append(float((vertices@up).min()))
                    else:
                        bottom_samples.append(float(position@up))
                points.append(position)
            relative = np.asarray(points)-origin
            radius = .5*np.linalg.norm(matrix[:3,:3].T@lateral)
            x, y = torch.as_tensor(relative@forward), torch.as_tensor(relative@lateral)
            hits = crossing_report(x, y/max(radius,1e-5), first, sign)
            if event.get('finite_span'):
                axis = matrix[:3,0]
                along_span = relative@axis/(.5*(axis@axis))
                annotate_span(hits,first,along_span)
            width = 0.
            if state.get('schema') == 'scene_baseline.spline_box.v1' and event['side'] in ('near', 'far'):
                from .spline_box import section_dimensions
                width = float(section_dimensions(state)[1])
            for hit in hits:
                if event.get('finite_span'):
                    low = np.interp(hit['frame']-first,np.arange(len(bottom_samples)),bottom_samples)
                    top = origin@up + radius
                    hit['clearance_radii'] = float((low-top)/max(radius,1e-5))
                else:
                    hit['clearance_radii'] = abs(hit['lateral_radii'])-1.-width/(2*max(radius,1e-5))
                hit['time_s'] = float(np.interp(hit['frame'], np.arange(n), bundle['times_s']))
            row = dict(location=location, hits=hits)
            if location.get('side_only'):
                at_witness = float(y[-1])
                row['side_at_witness'] = (bool(at_witness*sign > 0) if np.isfinite(at_witness) else None)
            result.append(row)
        checked = dict(kind='passage',event=event,crossings=result,gate_position=float(origin@forward))
        if event['side'] in ('near', 'far') and part['kind'] in ('box', 'cylinder', 'sphere'):
            inv = np.linalg.inv(matrix)
            intervals = set()
            for loc in event['crossings']:
                first, last = loc['frames']
                if loc.get('side_only'):
                    intervals.add((loc['part'], last, last))
                else:
                    intervals.update((loc['part'], t, t + 1) for t in range(first, last))
            sweep = []
            from .spline_joint import mesh_at_time
            for name, first, last in sorted(intervals):
                first_parts, last_parts = selected(first, subject, name), selected(last, subject, name)
                if not first_parts or not last_parts:
                    continue
                vertices, faces, _ = part_mesh(first_parts[0])
                last_vertices, _, _ = part_mesh(last_parts[0])
                if vertices.shape != last_vertices.shape:
                    continue
                samples = [vertices]
                if last != first:
                    if state.get('route') and first_parts[0]['kind'] == 'cage':
                        time = float((bundle['times_s'][first] + bundle['times_s'][last]) / 2)
                        samples.append(mesh_at_time(entities[subject], time)[0])
                    samples.append(last_vertices)
                local = np.asarray(samples) @ inv[:3, :3].T + inv[:3, 3]
                sweep.append(dict(part=name, frames=[first, last],
                                  penetration=sampled_penetration(local, faces, kind=part['kind'])))
            if sweep:
                checked['solid_sweep'] = sweep
                checked['sampled_penetration'] = max(row['penetration'] for row in sweep)
        if event.get('finite_span'):
            start = min(loc['frames'][0] for loc in event['crossings'])
            end = max(loc['frames'][1] for loc in event['crossings'])
            inv = np.linalg.inv(matrix)
            checks = []
            for name in {loc['part'] for loc in event['crossings']}:
                meshes = [selected(t,subject,name) for t in range(start,end+1)]
                if not all(items for items in meshes):
                    continue
                geometry = [part_mesh(items[0]) for items in meshes]
                samples = [np.asarray(verts)@inv[:3,:3].T+inv[:3,3] for verts,_,_ in geometry]
                if len({sample.shape for sample in samples}) == 1:
                    checks.append(sampled_penetration(samples,geometry[0][1]))
            if checks:
                checked['sampled_penetration'] = max(checks)
        return checked

    def relation_at(t, relation):
        sample = {label: selected(t, relation[label], relation.get(label+'_part'),
                                  relation.get(label+'_span'), relation.get(label+'_landmark'))
                  for label in ('subject', 'object')}
        a, b = sample['subject'], sample['object']
        result = dict(frame=t, subject_present=bool(a), object_present=bool(b))
        if relation['kind'] in ('occludes', 'in_front_of', 'above'):
            z, z_other = depth(t, a), depth(t, b)
            overlap = np.isfinite(z) & np.isfinite(z_other)
            result.update(projected_overlap=int(overlap.sum()),
                          subject_in_front=int((overlap & (z < z_other)).sum()))
            regions = [polygon_mask(item['polygon'],height,width)
                       for item in relation.get('source_regions', []) if item['frame'] == t]
            if regions:
                region = np.logical_or.reduce(regions)
                pair_front = overlap & (z < z_other) & region
                front_depth, owner = rendered(t)
                shown = (pair_front & visible(t)[relation['subject']]
                         & (z <= front_depth + 1e-6 * np.maximum(1., front_depth)))
                labels, counts = np.unique(owner[pair_front & ~shown], return_counts=True)
                blockers = {}
                for index, count in zip(labels, counts):
                    if index >= 0:
                        entity = parts(t)[index]['entity_id']
                        blockers[entity] = blockers.get(entity, 0) + int(count)
                result.update(source_region_pixels=int(region.sum()),
                              source_region_subject_projection=int((np.isfinite(z) & region).sum()),
                              source_region_object_projection=int((np.isfinite(z_other) & region).sum()),
                              source_region_overlap=int((overlap & region).sum()),
                              source_region_subject_in_front=int(pair_front.sum()),
                              source_region_subject_visible=int(shown.sum()),
                              source_region_occluders=blockers)
            if relation['kind'] in ('in_front_of', 'above', 'occludes'):
                result['max_bound_overlap'] = max((box_overlap(bound(x), bound(y))
                                                   for x in a for y in b), default=0.)
        return result

    rows = []
    for group in groups:
        for phase in group['phases']:
            rows.extend(crossing(window, event) for window, event in observed_events(phase))
            for relation in phase.get('relations', []):
                kind = relation['kind']
                if kind == 'visible':
                    eid = relation['subject']
                    rows.append(dict(kind=kind, event=relation,
                                     frames=[dict(frame=t, visible_pixels=int(visible(t)[eid].sum()))
                                             for t in relation['evidence_frames']]))
                    continue
                if kind == 'traverses':
                    passage = scene['passages'][relation['object']]
                    roots = np.asarray(entities[relation['subject']]['entity_to_world'])
                    first,last = phase['frames']
                    relative = (roots[first:last+1,:3,3]-passage['origin'])/passage['width']
                    d, lateral = relative@passage['inward'], relative@passage['right']
                    locations = [dict(frame=t,signed_distance=float(distance),lateral_offset=float(offset))
                                 for t,distance,offset in zip(range(first,last+1),d,lateral)]
                    for i in np.flatnonzero((d[:-1]<=0)&(d[1:]>0)):
                        fraction = -d[i]/(d[i+1]-d[i])
                        point = relative[i] + fraction*(relative[i+1]-relative[i])
                        x = float(point@passage['right'])
                        y = float(point@up)*passage['width']
                        opening_height = passage.get('height')
                        locations.append(dict(frame=float(first+i+fraction),signed_distance=0.,
                                              lateral_offset=x,height_above_threshold=y,crossing_sample=True,
                                              within_opening=bool(abs(x)<=.5 and
                                                  (opening_height is None or 0<=y<=opening_height))))
                    locations.sort(key=lambda row:row['frame'])
                    rows.append(dict(kind=kind,event=relation,frames=locations))
                    continue
                if kind == 'supported_by' and relation.get('action_ids'):
                    samples = []
                    source_contacts = {row['frame']: row['uv'] for row in relation.get('source_contacts', ())}
                    for t in relation['evidence_frames']:
                        a = selected(t,relation['subject'],relation['subject_part'])
                        b = selected(t,relation['object'],relation['object_part'])
                        if not a or not b:
                            samples.append(dict(frame=t, matches=False, reason='absent_modeled_contact_part'))
                            continue
                        surface = entities[relation['object']]
                        triangles = terrain_triangles(relation['object'], relation['object_part'])
                        anchors = relation.get('subject_anchors', [relation.get('subject_anchor')])
                        layout_plane = (b[0]['kind'] == 'plane' and
                                        surface['initialization'].get('representation') == 'layout_surface')
                        spline = (entities[relation['subject']].get('deformation', {}).get('schema') ==
                                  'scene_baseline.spline_box.v1')
                        source = (source_contacts[t], bundle['c2w'][t], bundle['K'][t], np.array([w,h])) if t in source_contacts else None
                        samples.append(dict(frame=t, **surface_contact_check(
                            a[0], b[0], anchors, layout_plane=layout_plane, spline=spline, triangles=triangles,
                            source=source, patch=relation.get('contact_patch'))))
                    rows.append(dict(kind=kind,event=relation,frames=samples))
                    continue
                if kind not in ('occludes', 'in_front_of', 'above'):
                    continue
                row = dict(kind=kind, event=relation,
                           frames=[relation_at(t, relation) for t in relation['evidence_frames']])
                if relation['kind'] == 'in_front_of' or relation.get('nonpenetrating'):
                    first, last = phase['frames']
                    row['bound_conflicts'] = []
                    for t in range(first, last+1):
                        a = parts(t, relation['subject'])
                        b = parts(t, relation['object'])
                        overlap = max((box_overlap(bound(x), bound(y)) for x in a for y in b), default=0.)
                        if overlap > 0:
                            row['bound_conflicts'].append(dict(frame=t, overlap_world_bound=overlap))
                rows.append(row)
    for spec in spatial.get('entities', []):
        eid = spec['id']
        if spec.get('facing_tracks'):
            from .rigid_facing import review_facing_track
            entity = entities[eid]
            axis = spec['rigid_pose']['front_axis']
            poses = np.asarray(entity['entity_to_world'])
            for track in spec['facing_tracks']:
                witnessed = {row['frame']: visible(row['frame'])[eid].sum() >= 8 for row in track['samples']}
                samples, changes = review_facing_track(track, poses, bundle['c2w'], axis, witnessed)
                rows.append(dict(kind='facing_track', entity=eid, event=track, frames=samples, changes=changes))
        if spec.get('image_tracks'):
            from .image_track import review_track
            for track in spec['image_tracks']:
                masks = {row['frame']: visible(row['frame'])[eid] for row in track['samples']}
                samples, changes = review_track(track, masks, np.array([width, height]))
                rows.append(dict(kind='image_track', entity=eid, event=track, frames=samples, changes=changes))
        for crop in spec.get('continuous_crop_spans', []):
            side = crop['side']
            dimension = shape[::-1][EDGES[side][0]]
            samples = []
            for row in crop.get('visible_context', []):
                t = row['frame']
                items = parts(t, eid)
                near = None
                if items:
                    vertices = np.concatenate([part_mesh(part)[0] for part in items])
                    value, _, valid = projected_edges(bundle, vertices[None], t, side)
                    near = float(value[0]) if valid[0] else None
                found = visible(t)[eid]
                samples.append(dict(frame=t, status='visible_clear_of_edge', visible_pixels=int(found.sum()),
                                    projected_edge=near, source_inward_gap=row['inward_gap'],
                                    matches=bool(found.any() and near is not None and near > 0)))
            for row in crop['samples']:
                t = row['frame']
                parts_at_frame = parts(t, eid)
                found = visible(t)[eid]
                extent, visible_matches = visible_crop(found, side, row['inward_extent'])
                near = None
                if parts_at_frame:
                    vertices = np.concatenate([part_mesh(part)[0] for part in parts_at_frame])
                    projected_near, _, valid = projected_edges(bundle,vertices[None],t,side)
                    near = float(projected_near[0]) if valid[0] else None
                clipped = near is not None and near <= 2/dimension
                samples.append(dict(frame=t, visible_pixels=int(found.sum()), projected_edge=near,
                                    source_inward_extent=row['inward_extent'], visible_inward_extent=extent,
                                    matches=bool(clipped and visible_matches)))
            rows.append(dict(kind='continuous_crop', entity=eid, event=crop,
                             frames=sorted(samples, key=lambda row: row['frame'])))
        for crop in spec.get('crop_spans', []):
            samples = []
            names = [crop['visible_part'], *crop.get('hidden_parts', [])]
            for row in crop['samples']:
                t = row['frame']
                all_parts = parts(t)
                _, labels = render_parts(all_parts, K[t], bundle['c2w'][t], *shape)
                own = parts(t, eid)
                counts = {}
                for name in names:
                    part = selected(t, eid, name)
                    index = next((i for i, value in enumerate(own) if part and value is part[0]), None)
                    if index is None:
                        counts[name] = 0
                    else:
                        scene_indices = [i for i, value in enumerate(all_parts) if value['entity_id'] == eid]
                        counts[name] = int((labels==scene_indices[index]).sum())
                samples.append(dict(frame=t, visible_pixels_by_part=counts))
            rows.append(dict(kind='partial_crop', entity=eid, event=crop, frames=samples))
        for gap in spec.get('unseen_intervals', []):
            first, last = gap['frames']
            rows.append(dict(kind='unseen_interval', entity=eid, event=gap,
                frames=[dict(frame=t, proxy_exists=bool(parts(t, eid)),
                             visible_pixels=int(visible(t)[eid].sum())) for t in range(first,last+1)]))
            for name in ('disappearance', 'reappearance'):
                if name not in gap:
                    continue
                event = gap[name]
                axis, side = SIDES[event['side']]
                extent = (width, height)[axis]
                samples = []
                for item in event['samples']:
                    t = item['frame']
                    mask = visible(t)[eid]
                    limits = interval(mask, axis)
                    source = item['visible_box']
                    sample = dict(frame=t, source_box=source, visible_pixels=int(mask.sum()))
                    matches = visible_box_match(mask, source)
                    if event['cause'] == 'frame_edge':
                        distance = None if limits is None else int(limits[0] if side < 0 else extent-limits[1])
                        sample['edge_distance_pixels'] = distance
                        if item.get('partial'):
                            matches = matches and distance is not None and distance <= 2
                    else:
                        occluders = event.get('occluders') or [event['occluder']]
                        front = depth(t, [part for name in occluders for part in parts(t, name)])
                        blocker = np.isfinite(front)
                        sample['occluder_axis_interval'] = interval(blocker, axis)
                        sample['proxy_visible_axis_interval'] = limits
                        if source is None:
                            body = depth(t, parts(t, eid))
                            projected = np.isfinite(body)
                            supported_cover = projected & (front < body)
                            sample['supported_cover_pixels'] = int(supported_cover.sum())
                            sample['amodal_pixels'] = int(projected.sum())
                            # Invisible evidence alone does not establish the 3D pose.
                            matches = matches and bool(projected.any() and supported_cover.sum() == projected.sum())
                    sample['matches'] = matches
                    samples.append(sample)
                rows.append(dict(kind=name, entity=eid, event=event, frames=samples))

    candidates = []
    corridors = [row['event'] for row in rows if row['kind'] == 'passage' and row['event'].get('corridor')]
    occupancy = {}
    if corridors or measure_occupancy:
        bindings = (verify(scene[key]) for key in ('geometry_manifest', 'hypothesis', 'masks_manifest'))
        _, _, _, _, masks, ids = load_observations(*bindings)
    if measure_occupancy:
        for eid, masks_by_frame in zip(ids, masks):
            if eid not in entities or entities[eid]['motion'] == 'static':
                continue
            intersection = union = 0
            for t, mask in enumerate(masks_by_frame):
                if not mask.any():
                    continue
                target = cv2.resize(mask.astype('uint8'), (width, height),
                                    interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
                predicted = visible(t)[eid]
                intersection += int((target & predicted).sum())
                union += int((target | predicted).sum())
            if union:
                occupancy[eid] = intersection / union
    if corridors:
        for event in corridors:
            subject, obstacle = event['subject'], event['object']
            if subject not in ids:
                continue
            source = [cv2.resize(mask.astype('uint8'), (width, height),
                                 interpolation=cv2.INTER_NEAREST).astype(bool)
                      for mask in masks[ids.index(subject)]]
            recorded = {gate['object_part'] for gate in event['corridor']}
            for part in entities[obstacle]['parts']:
                name = part['id']
                if name in recorded:
                    continue
                overlaps = [(t, int((np.isfinite(depth(t, selected(t, obstacle, name))) & mask).sum()))
                            for t, mask in enumerate(source) if mask.any()]
                positive = [(t, pixels) for t, pixels in overlaps if pixels]
                if positive:
                    candidates.append(dict(subject=subject, object=obstacle, object_part=name,
                                           source_mask_overlaps=positive))
    write_json(out, dict(scene=reference(scene_path), frames_hw=list(shape), events=rows,
               candidate_passages=candidates, source_occupancy_iou=occupancy, metrics_role='advisory_only'))
