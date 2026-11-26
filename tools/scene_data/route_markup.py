"""Request source-linked edits to a rendered route and replay admissible candidates."""
import argparse
from collections import defaultdict
from copy import deepcopy
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import ConvexHull

from scene_baseline.continuous_route_markup import (
    SOLIDS, controls_at, evaluate_route, fit_route, neighboring_penetrations, parse_route,
    route_contract, solid_parts, station_point,
)
from scene_baseline.event_review import review
from scene_baseline.geometry import part_mesh, scene_parts
from scene_baseline.local_occlusion_refinement import solid_penetrations
from scene_baseline.passage_views import export
from scene_baseline.route_markup_fit import fit_entity, marks, mode
from scene_baseline.scene import load_scene, validate_scene
from scene_baseline.source_visibility_constraints import source_occlusion_counts
from scene_baseline.storage import inside, new_run, read_json, reference, verify, write_json
from scene_baseline.terminal_sweep import observed_success, witnessed_crossings
from tools.scene_data.action_constraints import verify_actions
from tools.scene_data.vlm_client import VLMRequestError, chat_json, image_part, text_part, usage

PROMPT = """Propose a local motion correction for these synchronized source and fitted-proxy images.
Each frame has a source image and virtual orthographic canvases. The virtual views show current
model geometry. Use them to draw a possible correction supported by the original source.
Mark the absolute desired location of the named body station or root at specific offered
frames as normalized [x,y] coordinates on the named standalone canvas, never on a montage.
Use top for the support-plane route. Use side when the source supports a height correction.
Use source only for a directly visible named body station, never a guessed hidden position.
Several timed points describe a local track. A shoulder and hip can move differently in the same
frame. Keep observed order and clearance at all neighboring modeled obstacles, and preserve
visible entry, exit and contact in the source. Focus on the failing constraint. Do not move or
invent an obstacle, infer metric depth from occlusion alone, or return a point when the reference
or the route is ambiguous. Return JSON with one key points: an array of objects
{entity, landmark, canvas, evidence_id, uv:[x,y]}. Every evidence_id must be from the offered
evidence for that same entity and frame. Omit optional or uncertain edits. Return an empty array
when the available images do not support a bounded correction."""

ROUTE_PROMPT = """Describe one complete timed support-plane route through the offered source interval.
Use the source storyboard as evidence for travel direction and visits. The common top canvas
shows the current proxy track and modeled obstacle footprints for reference.
Separate synchronized panels show the whole body's occupied width and axis at sampled
frames. Use them to keep the approximate occupied body clear of the obstacles. Propose the
track of the moving proxy's center (middle of its body axis for a deformable proxy).
Use 3 to 32 waypoints with absolute normalized [x,y] coordinates on the standalone top canvas.
Cover the first and last offered frames. Add a waypoint at each material change of direction.
Report all source-bound gate IDs exactly once, in order of travel, with a proposed frame
and the source-supported near/far side. Near/far are camera-relative as specified for each gate,
not screen left/right. A gate marked boundary_side_allowed may be a boundary_side if the
same track is already passing it as the clip opens or has not finished as the clip ends.
All other visits use pass. Each side is evidence for the named station and its source window.
Give a representative witness frame in that window. The center sketch guides initialization.
The solver checks the original named station, even when it differs from the center.
Do not encode exact
clearance, borrow an obstacle's position as a waypoint, or add visits to unsupported members.
Use the additional named occlusions to guide the sketch before, between and after those visits.
For these members, retain the visible ordering without inferring a timed crossing from an occlusion.
Return JSON {route:{entity,waypoints:[{frame,uv:[x,y]}],
visits:[{gate,frame,side,relation}]}}. If source evidence cannot support the ordered route,
return {route:null,reason:"..."}."""


def source_storyboard(bundle, contract, out):
    first, last = contract['frames']
    frames = {first, last}
    for gate in contract['gates']:
        lo, hi = gate['frames']
        frames.update(c.get('witness_frame', (lo + hi) // 2) for c in gate['witnesses'])
    for observation in contract['occlusions']:
        frames.update(observation['frames'])
    frames.update(np.linspace(first, last, min(9, last - first + 1)).round().astype(int).tolist())
    frames = sorted(frames)
    if len(frames) > 16:
        frames = [frames[i] for i in np.linspace(0, len(frames) - 1, 16).round().astype(int)]
    width, height = 336, 206
    canvas = Image.new('RGB', (3 * width, ((len(frames) + 2) // 3) * height), '#17232d')
    draw = ImageDraw.Draw(canvas)
    for i, t in enumerate(frames):
        x, y = i % 3 * width, i // 3 * height
        image = Image.fromarray((bundle['rgb'][t] * 255).clip(0, 255).astype('uint8'))
        image.thumbnail((width, height - 21))
        canvas.paste(image, (x + (width - image.width) // 2, y + 20))
        draw.text((x + 7, y + 4), f'Frame {t} | {bundle["times_s"][t]:.2f}s', fill='white')
    path = out/'source_storyboard.jpg'
    canvas.save(path, quality=92)
    return reference(path)


def route_canvas(scene, contract, out):
    actor = next(e for e in scene['entities'] if e['id'] == contract['entity'])
    frames = range(contract['frames'][0], contract['frames'][1] + 1)
    roots = np.array([station_point(controls_at(actor, t), .5) for t in frames])
    up = np.asarray(scene['ground_normal'], float)
    up /= np.linalg.norm(up)
    along = np.asarray(contract['gates'][0]['forward'])
    basis = np.stack((along, np.cross(up, along)), axis=1)
    names = {g['obstacle'] for g in contract['gates']}
    labels = defaultdict(list)
    for gate in contract['gates']:
        labels[gate['obstacle'], gate['part']].append(gate['id'])
    for key in {(row['obstacle'], row['part']) for row in contract['occlusions']}:
        if key not in labels:
            labels[key].append(key[1])
    footprints = []
    for entity in scene['entities']:
        if entity['id'] not in names:
            continue
        pose = np.asarray(entity['entity_to_world'][0])
        for p in entity['parts']:
            if p['kind'] not in SOLIDS:
                continue
            matrix = pose @ np.asarray(p['canonical_to_entity'])
            vertices = part_mesh(dict(kind=p['kind'], canonical_to_world=matrix))[0]
            xy = vertices @ basis
            footprints.append((xy[ConvexHull(xy).vertices], labels[entity['id'], p['id']]))
    width, height = 920, 490
    scale_points = np.concatenate([roots @ basis, *[p for p, _ in footprints]])
    low, high = scale_points.min(0), scale_points.max(0)
    scale = min((width - 130) / max(high[0] - low[0], 1e-6),
                (height - 140) / max(high[1] - low[1], 1e-6))
    shift = np.array([width, height]) / 2 - (low + high) * scale / 2
    image = Image.new('RGB', (width, height), '#17232d')
    draw = ImageDraw.Draw(image)
    draw.text((18, 15), 'Common top canvas | purple = current center track | gray = modeled footprints',
              fill='white')
    for polygon, gate_ids in footprints:
        xy = polygon * scale + shift
        draw.polygon([tuple(p) for p in xy], fill='#657986')
        if gate_ids:
            x, y = xy.mean(0)
            draw.text((x + 6, y + 9), '/'.join(gate_ids), fill='white')
    xy = roots @ basis * scale + shift
    draw.line([tuple(p) for p in xy], fill='#bd91e4', width=3)
    for i in np.linspace(0, len(xy) - 1, min(8, len(xy))).round().astype(int):
        x, y = xy[i]
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill='#dbb5ff')
        draw.text((x + 4, y - 14), f'f{frames[i]}', fill='#dbb5ff')
    path = out/'route_top.jpg'
    image.save(path, quality=95)
    return dict(basis=basis.tolist(), size=[width, height], scale=float(scale),
                shift=shift.tolist(), image=reference(path))


def route_occupancy(scene, contract, view, out):
    eid = contract['entity']
    first, last = contract['frames']
    witnesses = [w.get('witness_frame', sum(w['frames'])//2)
                 for g in contract['gates'] for w in g['witnesses']]
    frames = sorted({first, last, *witnesses})
    picks = np.linspace(0, len(frames)-1, min(6, len(frames))).round().astype(int)
    width, height = view['size']
    background = Image.open(verify(view['image'])).convert('RGB')
    tile_w, tile_h = width // 2, height // 2
    canvas = Image.new('RGB', (2*tile_w, ((len(picks)+1)//2)*tile_h), '#17232d')
    basis = np.asarray(view['basis'])
    for i, index in enumerate(picks):
        t = frames[index]
        tile = background.copy()
        occupied = Image.new('RGBA', tile.size)
        fill = ImageDraw.Draw(occupied)
        for part in scene_parts(scene, t):
            if part['entity_id'] != eid:
                continue
            vertices, faces, _ = part_mesh(part)
            xy = vertices @ basis * view['scale'] + view['shift']
            for face in faces:
                fill.polygon([tuple(point) for point in xy[face]], fill=(198, 132, 232, 115))
            if part['kind'] == 'cage' and len(xy) % 4 == 0:
                centers = xy.reshape(-1, 4, 2).mean(1)
                fill.line([tuple(p) for p in centers], fill=(250, 207, 255, 255), width=3)
                for station, label in ((0, 'u=0'), (-1, 'u=1')):
                    fill.text(tuple(centers[station] + [5, 4]), label, fill='white')
        tile.paste(occupied, mask=occupied.getchannel('A'))
        draw = ImageDraw.Draw(tile)
        draw.rectangle((0, 0, width, 30), fill='#17232d')
        draw.text((14, 7), f'Frame {t} | current whole-body footprint', fill='white')
        canvas.paste(tile.resize((tile_w, tile_h), Image.Resampling.LANCZOS),
                     ((i % 2)*tile_w, (i // 2)*tile_h))
    path = out/'route_body_occupancy.jpg'
    canvas.save(path, quality=94)
    return reference(path)


def draw_route(request, plan, out, actor=None):
    view = request['route_canvas']
    image = Image.open(verify(view['image'])).convert('RGB')
    draw = ImageDraw.Draw(image)
    points = np.array([point['uv'] for point in plan['waypoints']]) * view['size'] - .5
    if actor is not None:
        start, end = request['route_contract']['frames']
        roots = np.array([station_point(controls_at(actor, t), .5) for t in range(start, end + 1)])
        fitted = roots @ np.asarray(view['basis']) * view['scale'] + view['shift']
        draw.line([tuple(p) for p in fitted], fill='#9ee984', width=3)
    draw.line([tuple(p) for p in points], fill='#56e3ed', width=3)
    for point, (x, y) in zip(plan['waypoints'], points):
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill='#56e3ed')
        draw.text((x + 6, y + 6), f'f{point["frame"]}', fill='#56e3ed')
    legend = 'Cyan = VLM proposal' + (' | Green = geometric candidate' if actor is not None else '')
    draw.text((18, 36), legend, fill='white')
    image.save(out, quality=95)


def query_route(scene, bundle, contract, request, out, feedback):
    request['route_contract'] = contract
    request['route_canvas'] = route_canvas(scene, contract, out)
    request['storyboard'] = source_storyboard(bundle, contract, out)
    request['occupancy'] = route_occupancy(scene, contract, request['route_canvas'], out)
    instructions = dict(entity=contract['entity'], frames=contract['frames'],
                        gates=[{k: g[k] for k in ('id', 'obstacle', 'part', 'side', 'time_range', 'witnesses',
                                                'evidence', 'boundary_side_allowed')} for g in contract['gates']],
                        occlusions=contract['occlusions'])
    if feedback:
        previous = read_json(feedback)
        if previous['baseline'] != request['scene'] or previous['status'] != 'semantic_conflict':
            raise ValueError('Route feedback needs the same baseline and a semantic conflict')
        request['feedback'] = reference(feedback)
        instructions['semantic_conflicts'] = previous['semantic_conflicts']
    write_json(out/'request.json', request)
    parts = [text_part(instructions),
             text_part('Source storyboard in chronological reading order'),
             image_part(verify(request['storyboard'])),
             text_part('Standalone common top canvas. Normalize points against this entire image.'),
             image_part(verify(request['route_canvas']['image'])),
             text_part('Current body occupation samples. Use the standalone top canvas for waypoint coordinates.'),
             image_part(verify(request['occupancy']))]
    try:
        raw, reply = chat_json(ROUTE_PROMPT, parts)
    except (VLMRequestError, ValueError) as exc:
        write_json(out/'report.json', dict(status='markup_request_failed', reason=type(exc).__name__))
        return
    write_json(out/'response.json', raw)
    write_json(out/'marks.json', dict(request=reference(out/'request.json'), reply=reply))
    write_json(out/'report.json', dict(status='proposed', usage=usage(raw), marks=reference(out/'marks.json')))


def review_inputs(model):
    context_path = model / 'geometry_review_context.json'
    context = read_json(context_path)
    scene_path = verify(context['scene'])
    if scene_path != (model/'fit/scene.json').resolve():
        raise ValueError('Route markup needs the reviewed baseline scene')
    audit = read_json(verify(context['audit']))
    if audit['scene'] != context['scene']:
        raise ValueError('Route audit and scene versions differ')
    return context_path, context, scene_path, audit


def failed_evidence(scene, events, required):
    actors = {e['id']: e for e in scene['entities'] if mode(e)}
    entities = {e['id']: e for e in scene['entities']}
    candidates = []
    for i, row in enumerate(events):
        kind, event = row['kind'], row['event']
        if kind == 'occludes' and event.get('enforce_local_order'):
            for sample in row['frames']:
                overlap, visible = source_occlusion_counts(sample)
                if overlap and visible * 2 >= overlap:
                    continue
                for endpoint, other in (('subject', 'object'), ('object', 'subject')):
                    actor, obstacle = event[endpoint], event[other]
                    if actor not in actors or not event.get('source_regions'):
                        continue
                    part = event.get(other+'_part')
                    landmarks = actors[actor].get('deformation', {}).get('landmarks', {})
                    station = event.get(endpoint+'_landmark')
                    if (entities[obstacle]['motion'] == 'static' and len(entities[obstacle]['parts']) > 1
                            and not part):
                        continue
                    candidates.append(dict(entity=actor, obstacle=obstacle, part=part, event_index=i,
                        landmark=station if station in landmarks else None, focus=sample['frame'],
                        kind='visible_depth_order', front=event['subject'], back=event['object'],
                        basis=event.get('evidence'), source_region=next(
                            (r['polygon'] for r in event['source_regions'] if r['frame'] == sample['frame']), None),
                        priority=4 if station else 2))
        elif kind == 'passage' and event['subject'] in actors:
            for crossing in row['crossings']:
                location = crossing['location']
                if location.get('side_only'):
                    passed = crossing.get('side_at_witness') is True
                else:
                    passed = any(hit.get('side_matches') is not False and hit.get('within_span') is not False
                                 and hit.get('clearance_radii', 0.) >= -.05 for hit in crossing['hits'])
                if passed:
                    continue
                candidates.append(dict(entity=event['subject'], obstacle=event['object'], part=event['object_part'],
                    event_index=i, landmark=location.get('landmark'), side=event.get('side'),
                    focus=location.get('witness_frame', sum(location['frames'])//2), window=location['frames'],
                    kind='passage', basis=event.get('evidence'), priority=3))
            for sample in row.get('solid_sweep', ()):
                if sample['penetration'] > .025:
                    candidates.append(dict(entity=event['subject'], obstacle=event['object'], part=event['object_part'],
                        event_index=i, focus=sample['frames'][0], window=sample['frames'], kind='solid_clearance',
                        basis=event.get('evidence'), priority=2))
        elif kind in ('image_track', 'continuous_crop'):
            actor = row.get('entity')
            if actor not in actors or not required.intersection(event.get('action_ids', ())):
                continue
            for sample in row['frames']:
                if not sample.get('matches'):
                    candidates.append(dict(entity=actor, event_index=i, focus=sample['frame'], kind=kind,
                                           basis=event.get('evidence'), priority=1))
    return candidates


def select_targets(scene, bundle, candidates, budget=6):
    if not candidates:
        return [], []
    # Spend each request on a few failures with a shared scene coordinate system.
    chosen = max(sorted({e['entity'] for e in candidates}),
                 key=lambda name: sum(e['priority'] for e in candidates if e['entity'] == name))
    entity = next(e for e in scene['entities'] if e['id'] == chosen)
    candidates = [e for e in candidates if e['entity'] == chosen]
    first = max(candidates, key=lambda e: (e['priority'], e['focus']))
    frame_count = len(bundle['times_s'])
    focus = [first['focus'], *first.get('window', []), first['focus'] - 1, first['focus'] + 1]
    focus.extend(e['focus'] for e in sorted(candidates, key=lambda e: (-e['priority'], e['focus'])))
    shown = entity['renderable']
    frames = list(dict.fromkeys(t for t in focus if 0 <= t < frame_count and shown[t]))[:budget]
    if not frames:
        return [], []
    points = [part_mesh(part)[0] for part in scene_parts(scene, frames[0]) if part['entity_id'] == chosen]
    if not points:
        return [], []
    scale = float(np.linalg.norm(np.ptp(np.concatenate(points), axis=0)))
    if scale < 1e-7:
        return [], []
    evidence = []
    for e in candidates:
        lo, hi = e.get('window', [e['focus']-1, e['focus']+1])
        offered = sorted(t for t in frames if lo <= t <= hi)
        if e['focus'] not in offered:
            continue
        evidence.append(dict(e, id=f'e{len(evidence)}', frames=offered))
    stations = entity.get('deformation', {}).get('landmarks', {})
    target = dict(entity=chosen, frames=frames, scale=scale, landmarks=['root', *sorted(stations)])
    return [target], evidence


def route_input_checks(scene, bundle, events, entity_id):
    """Keep source-pixel support for each fixture separate from moving-body fit."""
    from scene_baseline.route_markup_fit import source_pixels

    entities = {e['id']: e for e in scene['entities']}
    actor = entities[entity_id]
    by_member = defaultdict(list)
    for row in events:
        e = row['event']
        if row['kind'] != 'occludes' or not e.get('enforce_local_order'):
            continue
        for moving, fixed in (('subject', 'object'), ('object', 'subject')):
            fixture = e[fixed]
            part = e.get(fixed + '_part')
            if e[moving] != entity_id or entities[fixture]['motion'] != 'static' or not part:
                continue
            for frame in row['frames']:
                pixels = frame.get('source_region_pixels', 0)
                coverage = frame.get('source_region_' + fixed + '_projection')
                if pixels and coverage is not None:
                    by_member[fixture, part].append(dict(frame=frame['frame'], pixels=pixels, projected=coverage))
    fixtures = []
    for (fixture, part), samples in sorted(by_member.items()):
        missed = sorted({s['frame'] for s in samples if not s['projected']})
        conflict = len(missed) >= 2 and not any(s['projected'] for s in samples)
        fixtures.append(dict(entity=fixture, part=part, frames=missed, samples=samples,
                             status='projection_conflict' if conflict else 'observed_or_inconclusive'))
    section = []
    state = actor.get('deformation', {})
    wh = np.asarray(bundle['depth'].shape[:0:-1])
    for key, held_out in (('section_samples', False), ('section_holdout', True)):
        for row in state.get(key, ()):
            t = row['frame']
            mesh = next((p for p in scene_parts(scene, t) if p['entity_id'] == entity_id and p['kind'] == 'cage'), None)
            if mesh is None:
                continue
            rings = np.asarray(mesh['vertices']).reshape(-1, 4, 3)
            station = row['station']*(len(rings)-1)
            left = int(station)
            points = rings[left] + (station-left)*(rings[min(left+1, len(rings)-1)]-rings[left])
            projected = np.array([source_pixels(p, bundle, t) for p in points])
            if np.any(projected < -999.):
                continue
            expected = row['width']*wh[1]
            measured = float(np.ptp(projected @ row['normal']))
            section.append(dict(frame=t, held_out=held_out, source_px=expected, projected_px=measured,
                                error_fraction=abs(measured-expected)/max(expected, 1.)))
    return dict(entity=entity_id, fixtures=fixtures, section=section,
                section_status='with_holdout' if any(r['held_out'] for r in section) else
                               'fit_samples_only' if section else 'unmeasured')


def query(model, out, feedback=None):
    context_path, _, path, audit = review_inputs(model)
    scene, _, bundle = load_scene(path)
    actions = model/'action_coverage.json'
    required = set(read_json(actions)['required_failures']) if actions.is_file() else set()
    failures = failed_evidence(scene, audit['events'], required)
    targets, evidence = select_targets(scene, bundle, failures)
    out = new_run(out)
    request = dict(schema='scene_data.route_markup.v1', scene=reference(path), context=reference(context_path),
                   geometry=scene['geometry_manifest'])
    contracts = []
    checks = [route_input_checks(scene, bundle, audit['events'], eid)
              for eid in sorted({item['entity'] for item in failures})]
    structure_gaps = [dict(actor=item['entity'], **row) for item in checks for row in item['fixtures']
                      if row['status'] == 'projection_conflict']
    write_json(out/'input_checks.json', dict(entities=checks, structure_gaps=structure_gaps))
    blocked = {row['actor'] for row in structure_gaps}
    for item in checks:
        entity = item['entity']
        if entity in blocked:
            continue
        contract = route_contract(scene, bundle, audit['events'], entity,
                                  {x['event_index']: x for x in failures if x['entity'] == entity})
        if contract is not None:
            contracts.append(contract)
    if contracts:
        chosen = max(contracts, key=lambda contract: len(contract['gates']))
        query_route(scene, bundle, chosen, request, out, feedback)
        return
    if not evidence or targets[0]['entity'] in blocked:
        write_json(out/'report.json', dict(status='structure_evidence_gap' if structure_gaps else
                                          'no_supported_motion_targets', structure_gaps=structure_gaps))
        return
    frames = targets[0]['frames']
    obstacles = {e['obstacle'] for e in evidence if e.get('obstacle')}
    manifest_path = export(path, [], out/'panels', subjects=[targets[0]['entity']], obstacles=obstacles,
                           focus=frames, video=False, label_members=True)
    if manifest_path is None:
        write_json(out/'report.json', dict(status='no_visible_panels'))
        return
    manifest = read_json(manifest_path)
    views, previews = {}, []
    for t in manifest['frames']:
        row = Image.open(manifest_path.parent/f'frame_{t:04d}.jpg')
        # Source point normalization must use the full camera image without a label or letterbox.
        image = Image.fromarray((bundle['rgb'][t] * 255).clip(0, 255).astype('uint8'))
        for name in ('source', 'top', 'side'):
            key = f'{name}_{t:04d}'
            if name == 'source':
                panel = image.copy()
                panel.thumbnail((720, 720))
                transform = dict(size=list(panel.size))
            else:
                transform = manifest['view_maps'][name]
                x, y = transform['offset']
                w, h = transform['size']
                panel = row.crop((x, y, x+w, y+h))
            file = out/(key+'.jpg')
            panel.save(file, quality=95)
            views[key] = dict(transform, kind=name, frame=t, image=reference(file))
        preview = out/f'current_{t:04d}.jpg'
        width = manifest['view_maps']['top']['size'][0]
        row.crop((width, 0, 2*width, row.height)).save(preview, quality=93)
        previews.append(dict(frame=t, image=reference(preview)))
        row.close()
    request.update(views=views, previews=previews, targets=targets, evidence=evidence,
                   route_plane=np.asarray(manifest['view_maps']['top']['basis']).T.tolist())
    instructions = dict(targets=targets, evidence=evidence,
                        canvases=[dict(id=k, kind=v['kind'], frame=v['frame'], size=v['size']) for k,v in views.items()])
    if feedback:
        previous = read_json(feedback)
        if previous.get('baseline') != request['scene']:
            raise ValueError('Markup feedback belongs to a different baseline')
        request['feedback'] = reference(feedback)
        first_request = read_json(verify(previous['request']))
        witnesses = {row['id']: row for row in first_request['evidence']}
        instructions['prior_geometry_trials'] = [
            {k: trial[k] for k in ('scope', 'lost_checks', 'gained_checks', 'new_or_worse_penetrations',
                                  'penetration_conflicts', 'rejected_geometry', 'accepted') if k in trial}
            for trial in previous['trials'][:8]]
        instructions['invalid_point_indices'] = previous['rejected_marks']
        instructions['prior_points'] = [dict(point, witness=witnesses[point['evidence_id']])
                                         for point in previous['accepted_marks']]
    write_json(out/'request.json', request)
    parts = [text_part(instructions)]
    for preview in previews:
        t = preview['frame']
        parts.extend([text_part(f'frame {t}, current source-camera proxy, reference only'),
                      image_part(verify(preview['image']))])
        for name in ('source', 'top', 'side'):
            key = f'{name}_{t:04d}'
            parts.extend([text_part(key), image_part(verify(views[key]['image']))])
    try:
        feedback_prompt = (
            " A prior geometric trial was rejected. Use the recorded failure and the original frames. "
            "Change or withdraw points that introduce penetration or lose an existing witness. "
            "Prefer one well-supported time window to an edit of the whole path."
        )
        raw, reply = chat_json(PROMPT + (feedback_prompt if feedback else ''), parts)
    except (VLMRequestError, ValueError) as exc:
        write_json(out/'report.json', dict(status='markup_request_failed', reason=type(exc).__name__))
        return
    write_json(out/'response.json', raw)
    write_json(out/'marks.json', dict(request=reference(out/'request.json'), reply=reply))
    write_json(out/'report.json', dict(status='proposed', usage=usage(raw), marks=reference(out/'marks.json')))


def preserved_checks(events):
    checks = {('observed', *key) for key in observed_success(events)}
    checks |= {('crossing', *key) for key in witnessed_crossings(events)}
    for index, row in enumerate(events):
        checks.update(('sample', index, sample['frame']) for sample in row.get('frames', ())
                      if sample.get('matches') is True)
        checks.update(('change', index, *sample['frames']) for sample in row.get('changes', ())
                      if sample.get('matches') is True)
    return checks


def compare(before, after, spatial, finite, actors, *, additional_gain=False):
    old, new = before['events'], after['events']
    if len(old) != len(new) or any(a['kind'] != b['kind'] or a['event'] != b['event'] for a, b in zip(old, new)):
        raise ValueError('Candidate changed the source event contract')
    checks_before, checks_after = preserved_checks(old), preserved_checks(new)
    actions_before, actions_after = [{a['id'] for a in verify_actions(spatial.get('action_ledger', []), e, finite)
                                     if a['required'] and a['status'] == 'verified'} for e in (old,new)]
    p_before, p_after = solid_penetrations(old), solid_penetrations(new)
    conflicts = [key for key, value in p_after.items()
                 if value > .025 and (p_before.get(key, 0.) <= .025 or value > p_before[key] + .01)]
    for index, (a, b) in enumerate(zip(old, new)):
        a_depth, b_depth = a.get('sampled_penetration'), b.get('sampled_penetration')
        if a_depth is not None and b_depth is not None and b_depth > max(.025, a_depth + .01):
            conflicts.append((index, 'sweep'))
    lost, added = checks_before - checks_after, checks_after - checks_before
    worse_iou = {eid for eid, iou in before['source_occupancy_iou'].items()
                 if after['source_occupancy_iou'].get(eid, 0.) < iou - (.012 if eid in actors else .003)}
    improved_clearance = sum(p_after.values()) < sum(p_before.values()) - .02
    conflict_details = [dict(event_index=key[0], kind=new[key[0]]['kind'],
                             subject=new[key[0]]['event'].get('subject'),
                             obstacle=new[key[0]]['event'].get('object'),
                             member=new[key[0]]['event'].get('object_part'), scope=list(key[1:]))
                        for key in conflicts]
    result = dict(lost_checks=sorted(lost), gained_checks=sorted(added), lost_actions=sorted(actions_before-actions_after),
                  gained_actions=sorted(actions_after-actions_before), new_or_worse_penetrations=len(conflicts),
                  penetration_conflicts=conflict_details,
                  baseline_iou=before['source_occupancy_iou'], candidate_iou=after['source_occupancy_iou'],
                  penetration_delta=sum(p_after.values())-sum(p_before.values()))
    result['accepted'] = (not lost and not result['lost_actions'] and not conflicts and not worse_iou
                          and p_before.keys() <= p_after.keys() and
                          bool(added or result['gained_actions'] or improved_clearance or additional_gain))
    return result


def candidate_windows(annotations):
    # Try the drawing together, then avoid coupling independent landmarks and time windows.
    yield 'all', annotations, 1., 2
    yield 'all', annotations, .5, 2
    yield 'all', annotations, 1., 0
    windows = defaultdict(list)
    for row in annotations:
        windows[row['entity'], row['evidence_id']].append(row)
    if len(windows) > 1:
        for (_, evidence), rows in list(windows.items())[:5]:
            yield evidence, rows, 1., 1


def solve_route(scene, path, context, request, doc, bundle, out):
    contract, view = request['route_contract'], request['route_canvas']
    verify(view['image'])
    result = dict(mode='continuous_route', baseline=reference(path), request=doc['request'], trials=[])
    outcome, conflicts = parse_route(doc['reply'], contract)
    if outcome is None:
        result.update(status='semantic_conflict' if conflicts else 'no_route_proposed', semantic_conflicts=conflicts)
        write_json(out/'report.json', result)
        return
    result['route'] = outcome
    draw_route(request, outcome, out/'route_proposal.jpg')
    result['proposal'] = reference(out/'route_proposal.jpg')
    entity = contract['entity']
    index, actor = next((i, e) for i, e in enumerate(scene['entities']) if e['id'] == entity)
    solids = solid_parts(scene, contract)
    times = bundle['times_s']
    baseline_collision = neighboring_penetrations(scene, contract, solids, times)
    groups, spatial, finite = context['groups'], context['spatial'], context['finite_report'] or {}
    baseline_file = out/'baseline_events.json'
    review(path, groups, spatial, baseline_file, measure_occupancy=True)
    baseline = read_json(baseline_file)
    baseline_passes = evaluate_route(baseline['events'], contract, outcome)
    result['baseline_visits'] = baseline_passes
    already_passed = {row['gate'] for row in baseline_passes if row['matches']}
    chosen = None
    relations = [row['event'] for row in baseline['events'] if row['kind'] == 'occludes'
                 and row['event'].get('enforce_local_order')]
    for i, sketch_seed in enumerate((False, True)):
        strength = .35
        trial = new_run(out/f'route_{i}')
        try:
            updated = fit_route(actor, bundle, contract, outcome, view, solids, strength,
                                sketch_seed=sketch_seed, scene=scene, events=relations)
            candidate = deepcopy(scene)
            candidate['entities'][index] = updated
            validate_scene(candidate, len(times))
        except ValueError as exc:
            result['trials'].append(dict(strength=strength, sketch_seed=sketch_seed, rejected_geometry=str(exc)))
            continue
        draw_route(request, outcome, trial/'route_overlay.jpg', updated)
        target = trial/'scene.json'
        write_json(target, candidate)
        events = trial/'events.json'
        review(target, groups, spatial, events, measure_occupancy=True)
        candidate_audit = read_json(events)
        passes = evaluate_route(candidate_audit['events'], contract, outcome)
        gained_visits = [row['gate'] for row in passes if row['matches'] and row['gate'] not in already_passed]
        measured = compare(baseline, candidate_audit, spatial, finite, {entity},
                           additional_gain=bool(gained_visits))
        collision = neighboring_penetrations(candidate, contract, solids, times)
        new_penetrations = [dict(obstacle=o, part=p, frame=t, depth=v)
                            for (o, p, t), v in collision.items()
                            if baseline_collision.get((o, p, t), 0.) <= .025
                            or v > baseline_collision[o, p, t] + .01]
        accepted = measured['accepted'] and not new_penetrations and all(c['matches'] for c in passes)
        measured.update(accepted=accepted, visits=passes, gained_route_visits=gained_visits,
                        neighboring_conflicts=new_penetrations,
                        overlay=reference(trial/'route_overlay.jpg'))
        result['trials'].append(dict(strength=strength, sketch_seed=sketch_seed,
                                     scene=reference(target), audit=reference(events), **measured))
        score = (len(measured['gained_actions']), len(measured['gained_checks']), -measured['penetration_delta'])
        if accepted and (chosen is None or score > chosen[0]):
            chosen = score, reference(target), reference(events)
    result['status'] = 'retained_baseline'
    if chosen is not None:
        result.update(status='adopted', scene=chosen[1], audit=chosen[2], selected_scope='continuous_route')
    write_json(out/'report.json', result)


def solve(model, response_path, out):
    context_path, context, path, _ = review_inputs(model)
    doc = read_json(response_path)
    request = read_json(verify(doc['request']))
    scene, _, bundle = load_scene(path)
    if (request['scene'] != reference(path) or request['context'] != reference(context_path)
            or request['geometry'] != scene['geometry_manifest']):
        raise ValueError('The route drawing belongs to a different model revision')
    if 'route_contract' in request:
        solve_route(scene, path, context, request, doc, bundle, new_run(out))
        return
    for canvas in request['views'].values():
        verify(canvas['image'])
    out = new_run(out)
    masks = {}
    if scene.get('source_masks'):
        with np.load(verify(scene['source_masks']), allow_pickle=False) as archive:
            masks = dict(zip(archive['ids'].tolist(), archive['masks']))
    annotations, rejected = marks(doc['reply'], request, scene, masks)
    result = dict(status='no_valid_marks', baseline=reference(path), request=doc['request'],
                  accepted_marks=annotations, rejected_marks=rejected, trials=[])
    if not annotations:
        write_json(out/'report.json', result)
        return
    groups, spatial, finite = context['groups'], context['spatial'], context['finite_report'] or {}
    baseline_file = out/'baseline_events.json'
    review(path, groups, spatial, baseline_file, measure_occupancy=True)
    baseline = read_json(baseline_file)
    chosen = None
    for index, (scope, window, weight, pad) in enumerate(candidate_windows(annotations)):
        actors = {a['entity'] for a in window}
        candidate = deepcopy(scene)
        trial = new_run(out/f'candidate_{index}')
        try:
            for i, entity in enumerate(candidate['entities']):
                if entity['id'] in actors:
                    points = [a for a in window if a['entity'] == entity['id']]
                    candidate['entities'][i] = fit_entity(entity, points, request, bundle, weight, pad)
            validate_scene(candidate, len(bundle['times_s']))
        except ValueError as exc:
            result['trials'].append(dict(scope=scope, weight=weight, pad=pad, rejected_geometry=str(exc)))
            continue
        target = trial/'scene.json'
        write_json(target, candidate)
        events = trial/'events.json'
        review(target, groups, spatial, events, measure_occupancy=True)
        measured = compare(baseline, read_json(events), spatial, finite, actors)
        result['trials'].append(dict(scope=scope, weight=weight, pad=pad, scene=reference(target), audit=reference(events), **measured))
        score = (len(measured['gained_actions']), len(measured['gained_checks']), -measured['penetration_delta'])
        if measured['accepted'] and (chosen is None or score > chosen[0]):
            chosen = score, reference(target), reference(events), scope
    result['status'] = 'retained_baseline'
    if chosen:
        result.update(status='adopted', scene=chosen[1], audit=chosen[2], selected_scope=chosen[3])
    write_json(out/'report.json', result)


def publish(model, report_path, out):
    """Build a normal review packet and conditioning render for the selected scene."""
    from shutil import copyfile
    from scene_baseline.component_quality import evaluate
    from scene_baseline.passage_events import observed_events
    from scene_baseline.render_proxy import main as render
    from scene_baseline.review_scene_v16 import review as visual_review
    from scene_baseline.spatial_feedback import render as spatial_feedback
    from tools.scene_data.agent_review import prepare
    from tools.scene_data.code_snapshot import freeze_code
    from tools.scene_data.observation_timeline import review_focus
    from tools.scene_data.route_acceptance import assessment

    context_path, context, path, _ = review_inputs(model)
    report = read_json(report_path)
    selected = verify(report['scene'])
    checked = verify(report['audit'])
    result = read_json(model/'result.json')
    if report['status'] != 'adopted' or report['baseline'] != reference(path) or result['scene'] != reference(path):
        raise ValueError('Route candidate is not bound to this baseline')
    audit = read_json(checked)
    if audit['scene'] != reference(selected):
        raise ValueError('Selected route lacks its exact geometry audit')
    request = read_json(verify(report['request']))
    if request['context'] != reference(context_path):
        raise ValueError('Route candidate changed its source evidence')
    recipe = read_json(model/'recipe.json')
    policy = read_json(model/'review_policy.json')
    run_id = recipe['id'] + '_n50'
    out = new_run(out)
    freeze_code(out, Path(__file__).parent)
    for name in ('recipe.json', 'review_policy.json', 'plan.json', 'agent_planning_packet.json',
                 'source_action_quality.json', 'structure_hypotheses.json', 'candidate_selection.json',
                 'interaction_hypotheses.json', 'bound_interaction_hypotheses.json', 'part_binding.json',
                 'spatial_hypotheses.json', 'finite_geometry.json'):
        src = model/name
        if src.is_file():
            (out/name).symlink_to(src.resolve())
    (out/run_id).symlink_to((model/run_id).resolve(), target_is_directory=True)
    (out/'initial').symlink_to((model/'initial').resolve(), target_is_directory=True)
    (out/'fit').mkdir()
    final = out/'fit/scene.json'
    copyfile(selected, final)
    # Bind the audit to the identical scene handed to the renderer.
    audit['scene'] = reference(final)
    write_json(out/'final_events.json', audit)
    write_json(out/'geometry_review_context.json', dict(context, scene=reference(final),
                                                       audit=reference(out/'final_events.json')))
    groups, spatial = context['groups'], context['spatial']
    ledger = spatial.get('action_ledger')
    if ledger:
        actions = verify_actions(ledger, audit['events'], context['finite_report'] or {})
        write_json(out/'action_coverage.json', dict(scene=reference(final), actions=actions,
            required_failures=[a['id'] for a in actions if a['required'] and a['status'] != 'verified']))
    phases = [item for group in groups for phase in group['phases'] for item in observed_events(phase)]
    if phases:
        export(final, phases, out/'passage_final', path)
        write_json(out/'route_acceptance.json', dict(scene=reference(final), **assessment(audit['events'])))
    subjects, obstacles, focus, detailed = review_focus(spatial.get('source_observations', {}), {},
                                                        groups, audit['events'])
    modeled, _, _ = load_scene(final)
    known = {e['id'] for e in modeled['entities']}
    subjects = (subjects or {row['entity'] for row in report['accepted_marks']}) & known
    export(final, phases, out/'scene_views', path, subjects=subjects, obstacles=obstacles & known,
           focus=focus, video=detailed or bool(phases))
    visual_review(out/'initial/scene.json', final, out/'review')
    evaluate(final, out/'components.json')
    argv = sys.argv
    try:
        sys.argv = [argv[0], '--scene', str(final), '--out', str(out/'render'), '--width', '256']
        render()
    finally:
        sys.argv = argv
    if spatial:
        spatial_feedback(final, out/'spatial_feedback')
    result.update(recipe=reference(out/'recipe.json'), scene=reference(final), route_markup=reference(report_path),
                  reason='The source-linked motion candidate is ready for independent visual review.',
                  diagnostics=dict(whole_scene=reference(out/'review/review.json'),
                                   components=reference(out/'components.json'),
                                   final_events=reference(out/'final_events.json')))
    write_json(out/'result.json', result)
    prepare(out, recipe, result, out/run_id, policy['revision_parent'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('query', 'solve', 'publish'))
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--input', type=Path)
    parser.add_argument('--feedback', type=Path)
    args = parser.parse_args()
    if args.stage == 'query':
        query(inside(args.model), inside(args.out), inside(args.feedback) if args.feedback else None)
    elif args.input is None:
        parser.error('This stage needs --input')
    elif args.stage == 'solve':
        solve(inside(args.model), inside(args.input), inside(args.out))
    else:
        publish(inside(args.model), inside(args.input), inside(args.out))


if __name__ == '__main__':
    main()
