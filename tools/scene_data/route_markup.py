"""Request source-linked edits to a rendered route and replay admissible candidates."""
import argparse
from collections import defaultdict
from copy import deepcopy
import sys
from pathlib import Path

import numpy as np
from PIL import Image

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


def query(model, out, feedback=None):
    context_path, _, path, audit = review_inputs(model)
    scene, _, bundle = load_scene(path)
    actions = model/'action_coverage.json'
    required = set(read_json(actions)['required_failures']) if actions.is_file() else set()
    targets, evidence = select_targets(scene, bundle, failed_evidence(scene, audit['events'], required))
    out = new_run(out)
    if not evidence:
        write_json(out/'report.json', dict(status='no_supported_motion_targets'))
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
    request = dict(schema='scene_data.route_markup.v1', scene=reference(path), context=reference(context_path),
                   geometry=scene['geometry_manifest'], views=views, previews=previews, targets=targets, evidence=evidence,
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


def compare(before, after, spatial, finite, actors):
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
                          bool(added or result['gained_actions'] or improved_clearance))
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


def solve(model, response_path, out):
    context_path, context, path, _ = review_inputs(model)
    doc = read_json(response_path)
    request = read_json(verify(doc['request']))
    scene, _, bundle = load_scene(path)
    if (request['scene'] != reference(path) or request['context'] != reference(context_path)
            or request['geometry'] != scene['geometry_manifest']):
        raise ValueError('The route drawing belongs to a different model revision')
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
