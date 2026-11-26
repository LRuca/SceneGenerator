"""Try local portions of a scene-aware spline fit on the actual renderable sweep."""
from copy import deepcopy

import numpy as np

from .event_review import review
from .scene import load_scene, validate_scene
from .source_visibility_constraints import source_occlusion_counts
from .spline_box import SCHEMA
from .storage import new_run, read_json, reference, write_json
from .terminal_sweep import observed_success, witnessed_crossings


def eligible_entities(scene, events):
    local = {e['id'] for e in scene['entities']
             if e.get('deformation', {}).get('schema') == SCHEMA
             and 'route' not in e['deformation']}
    return {row['event'][side] for row in events if row['kind'] == 'occludes'
            and any(overlap > 0 and count * 2 < overlap for overlap, count in
                    map(source_occlusion_counts, row['frames']))
            for side in ('subject', 'object') if row['event'].get(side + '_landmark')
            and row['event'][side] in local}


def blend_controls(actor, proposal, frame, radius):
    state = actor['deformation']
    other = proposal['deformation']
    for t in range(max(0, frame - radius), min(len(state['controls']), frame + radius + 1)):
        alpha = 1. - abs(t - frame) / (radius + 1)
        base = np.asarray(actor['entity_to_world'][t])
        moved = np.asarray(proposal['entity_to_world'][t])
        before = np.asarray(state['controls'][t])
        points = np.asarray(other['controls'][t]) @ moved[:3, :3].T + moved[:3, 3] - base[:3, 3]
        after = points @ base[:3, :3]
        state['controls'][t] = ((1. - alpha) * before + alpha * after).tolist()


def solid_penetrations(events):
    return {(i, sample['part'], *sample['frames']): sample['penetration']
            for i, row in enumerate(events) for sample in row.get('solid_sweep', ())}


def select(baseline_path, baseline_report, proposal_path, groups, spatial, out, *, finite_report):
    """Preserve validated visibility, motion order and solid clearance when adopting local controls."""
    from tools.scene_data.action_constraints import verify_actions

    scene, _, bundle = load_scene(baseline_path)
    proposal, _, _ = load_scene(proposal_path)
    eligible = eligible_entities(scene, baseline_report['events'])
    if not eligible:
        return baseline_path
    folder = new_run(out)
    candidate_actors = {e['id']: e for e in proposal['entities'] if e['id'] in eligible
                        and e.get('deformation', {}).get('schema') == SCHEMA
                        and 'route' not in e['deformation']}
    proposal_audit = folder/'proposal_events.json'
    review(proposal_path, groups, spatial, proposal_audit)
    baseline_events = baseline_report['events']
    gains = observed_success(read_json(proposal_audit)['events']) - observed_success(baseline_events)
    targets = set()
    for index, t in gains:
        row = baseline_events[index]
        if row['kind'] != 'occludes':
            continue
        rel = row['event']
        targets.update((rel[side], t) for side in ('subject', 'object') if rel.get(side + '_landmark')
                       and rel[side] in candidate_actors)
    trials, selected = [], []
    finite_report = finite_report or {}
    current = baseline_report
    ledger = spatial.get('action_ledger', [])
    previous_path = baseline_path
    for eid, frame in sorted(targets):
        best = None
        events = current['events']
        old_p = solid_penetrations(events)
        old_pass = observed_success(events)
        old_order = witnessed_crossings(events)
        verified = {row['id'] for row in verify_actions(ledger, events, finite_report)
                    if row['required'] and row['status'] == 'verified'}
        for radius in (0, 1):
            candidate = deepcopy(scene)
            actor = next(e for e in candidate['entities'] if e['id'] == eid)
            update = candidate_actors[eid]
            if np.shape(actor['deformation']['controls']) != np.shape(update['deformation']['controls']):
                continue
            blend_controls(actor, update, frame, radius)
            validate_scene(candidate, len(bundle['depth']))
            stage = new_run(folder/f'{eid}_{frame}_{radius}')
            path = stage/'scene.json'
            candidate['local_occlusion_refinement'] = dict(
                input_scene=reference(previous_path), proposal_scene=reference(proposal_path),
                entity=eid, frame=frame, radius=radius)
            write_json(path, candidate)
            audit = stage/'events.json'
            review(path, groups, spatial, audit, measure_occupancy=True)
            result = read_json(audit)
            found = observed_success(result['events'])
            penetrations = solid_penetrations(result['events'])
            new_collisions = sum(value > .025 and old_p.get(key, 0.) <= .025
                                 for key, value in penetrations.items())
            lost = old_pass - found
            missed_order = old_order - witnessed_crossings(result['events'])
            passed = {row['id'] for row in verify_actions(ledger, result['events'], finite_report)
                      if row['required'] and row['status'] == 'verified'}
            overlap = result['source_occupancy_iou'].get(eid, 0.)
            total = sum(penetrations.values())
            peak = max(penetrations.values(), default=0.)
            accepted = (not lost and not missed_order and not new_collisions and verified <= passed
                        and found > old_pass and old_p.keys() <= penetrations.keys()
                        and total <= sum(old_p.values()) + 1e-6 and peak <= max(old_p.values(), default=0.) + 1e-6
                        and overlap >= baseline_report['source_occupancy_iou'].get(eid, 0.) - .002)
            row = dict(entity=eid, frame=frame, radius=radius, accepted=accepted, additions=len(found - old_pass),
                       lost_checks=len(lost), missed_crossings=len(missed_order), new_collisions=new_collisions,
                       penetration=total, occupancy_iou=overlap)
            trials.append(row)
            score = (len(passed), len(found), -total, overlap)
            if accepted and (best is None or score > best[0]):
                best = score, candidate, result, path, row
        if best is not None:
            _, scene, current, previous_path, row = best
            selected.append(row)
    write_json(folder/'report.json', dict(input_scene=reference(baseline_path), final_scene=reference(previous_path),
                                         trials=trials, accepted=selected))
    return previous_path
