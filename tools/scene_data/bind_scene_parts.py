"""Bind source member tracks to fitted geometry before solving interactions."""
from collections import defaultdict
from copy import deepcopy

import numpy as np
from scipy.optimize import linear_sum_assignment

from scene_baseline.geometry import render_parts, scene_parts
from scene_baseline.structure_refinement import polygon_mask


def bind_members(scene, arrays, tracks, width=256):
    h, w = arrays["depth"].shape[1:]
    height = round(width*h/w)
    scale = np.array([[width/w, 0, (width/w-1)/2], [0, height/h, (height/h-1)/2], [0, 0, 1]])
    K = scale @ arrays["K"]
    entities = {e["id"]: e for e in scene["entities"]}
    bindings, report = {}, {}
    for eid, frames in tracks.items():
        if eid not in entities or entities[eid]["motion"] != "static":
            continue
        entity = entities[eid]
        names = [p["id"] for p in entity["parts"]]
        source = sorted({row["id"] for frame in frames.values() for row in frame})
        scores = np.zeros((len(source), len(names)))
        counts = np.zeros(len(source))
        endpoint_errors = defaultdict(list)
        for t, rows in sorted((int(t), rows) for t, rows in frames.items()):
            parts = scene_parts(dict(entities=[entity]), t)
            if len(parts) != len(names):
                continue
            projections = [np.isfinite(render_parts([part], K[t], arrays["c2w"][t], height, width)[0])
                           for part in parts]
            for row in rows:
                area = polygon_mask(row["polygon"], height, width)
                if area.sum() < 3:
                    continue
                i = source.index(row["id"])
                counts[i] += 1
                scores[i] += [2.*(area & p).sum()/max(area.sum()+p.sum(), 1) for p in projections]
                source_xy = np.argwhere(area)[:, ::-1]
                edge = np.asarray(row["polygon"])
                axis = (edge[2:].mean(0) - edge[:2].mean(0)) * [width, height]
                if np.linalg.norm(axis) < 2.:
                    continue
                axis /= np.linalg.norm(axis)
                v = source_xy @ axis
                for j, pixels in enumerate(projections):
                    if not (area & pixels).any():
                        continue
                    projected = np.argwhere(pixels)[:, ::-1] @ axis
                    errors = np.abs([v.min()-projected.min(), v.max()-projected.max()])/max(np.ptp(v), 1.)
                    endpoint_errors[i, j].append(errors)
        scores /= counts[:, None].clip(1)
        ids, fitted = linear_sum_assignment(-scores)
        mapping = {}
        vertical = {}
        for i, j in zip(ids, fitted):
            rivals = np.delete(scores[i], j)
            if scores[i, j] >= .13 and scores[i, j] >= rivals.max(initial=0.) + .025:
                mapping[source[i]] = names[j]
                errors = endpoint_errors[i, j]
                if errors:
                    median = np.median(errors, axis=0)
                    vertical[source[i]] = dict(endpoint_residual_fraction=median.tolist(), frames=len(errors),
                                               status="inspect" if median.max() > .2 else "aligned",
                                               meaning="comparison with projected source strip endpoints")
        bindings[eid] = mapping
        report[eid] = dict(mapping=mapping, endpoint_verification=vertical, unbound=sorted(set(source)-mapping.keys()),
                           scores={name: {names[j]: round(float(value), 4) for j, value in enumerate(row)}
                                   for name, row in zip(source, scores)})
    return bindings, report


def station_direction(entity, forward):
    """Compare observed world-space body orientation with the route direction."""
    state = entity["deformation"]
    if "controls" not in state:
        return 1  # compatibility with externally authored sweep hypotheses
    controls = np.asarray(state["controls"])
    frames = state.get("fit_frames", np.flatnonzero(entity["renderable"]).tolist())
    poses = np.asarray(entity["entity_to_world"])[frames, :3, :3]
    ends = controls[frames, -1] - controls[frames, 0]
    world = np.einsum("nij,nj->ni", poses, ends)
    cosine = world @ (forward / np.linalg.norm(forward)) / np.linalg.norm(world, axis=1).clip(1e-8)
    votes = cosine[abs(cosine) >= .25]
    if len(votes) < 2 or abs(np.sign(votes).mean()) < .5:
        return None
    return 1 if np.median(votes) > 0 else -1


def order_source_crossings(event, entities, up):
    """Order overlapping source windows using the observed travel direction."""
    crossings = event["crossings"]
    if (not event.get("source_candidate") or len(crossings) < 2
            or event["side"] not in ("near", "far") or event["axis"][-1] == "y"):
        return
    actor, obstacle = (entities[event[key]] for key in ("subject", "object"))
    state = actor.get("deformation", {})
    stations = state.get("landmarks", {})
    names = [row.get("landmark") for row in crossings]
    if "controls" not in state or not all(name in stations for name in names):
        return
    vector = np.asarray(obstacle["entity_to_world"][0])[:3, "xyz".index(event["axis"][-1])].copy()
    vector -= (vector @ up)*up
    if event["axis"].startswith("-"):
        vector *= -1
    if np.linalg.norm(vector) <= 1e-6:
        return
    direction = station_direction(actor, vector)
    if direction is None:
        return
    ordered = sorted(crossings, key=lambda row: -direction*stations[row["landmark"]]["station"])
    earliest = -np.inf
    for row in ordered:
        if row.get("side_only"):
            continue
        start, end = row["frames"]
        earliest = max(earliest+.01, start)
        if earliest >= end:
            return
    event["crossings"] = ordered


def compatible_crossings(gates, stations, sign):
    """Find a consistent subset under gate order and front-to-rear station order."""
    ranked, side_only = [], {}
    for g, gate in enumerate(gates):
        for row in gate["crossings"]:
            name = row["landmark"]
            if name in stations:
                if row.get("side_only"):
                    side_only.setdefault((g,name), row)
                    continue
                start, end = row["frames"]
                ranked.append((-row.get("witness_strength", 1), end-start, g, name, row))
    chosen, rejected = {}, []

    def feasible(trial):
        ordered = sorted(trial, key=lambda k: (k[0], -sign*stations[k[1]]["station"]))
        earliest = {}
        for gate, name in ordered:
            start, end = trial[gate, name]["frames"]
            prior = [value + .01 for (g, n), value in earliest.items() if n == name or g == gate]
            earliest[gate, name] = max([start, *prior])
            if earliest[gate, name] > end:
                return False
        return True

    for _, _, gate, name, row in sorted(ranked, key=lambda item: item[:4]):
        key = gate, name
        if key in chosen:
            continue
        trial = dict(chosen)
        trial[key] = row
        if feasible(trial):
            chosen = trial
        else:
            rejected.append(dict(part=gates[gate]["object_part"], landmark=name, frames=row["frames"]))
    for key, row in side_only.items():
        chosen.setdefault(key, row)
    result = []
    for g, gate in enumerate(gates):
        crosses = [row for (i, _), row in chosen.items() if i == g]
        crosses.sort(key=lambda row: -sign*stations[row["landmark"]]["station"])
        if crosses:
            result.append(dict(gate, crossings=crosses))
    return result, rejected


def terminal_surface_gate(subject, obstacle, parts, root, forward, up, last, relations):
    """Offer a route exit control from repeated, named local depth evidence."""
    center = (root @ np.asarray(parts[last]["object_part"]["unused"])) if False else None
    last_part = parts[last["object_part"]]
    end = (root @ np.asarray(last_part["canonical_to_entity"]))[:3, 3] @ forward
    following = []
    for name, part in parts.items():
        if part["kind"] != "cylinder":
            continue
        matrix = root @ np.asarray(part["canonical_to_entity"])
        along = matrix[:3, 3] @ forward
        if along > end + 1e-5 and abs(matrix[:3, 1] @ up) > .99*np.linalg.norm(matrix[:3, 1]):
            following.append((along, name))
    if not following:
        return None
    _, name = min(following)
    frames = defaultdict(set)
    for rel in relations:
        if rel["kind"] != "occludes" or not rel.get("require_overlap") or not rel.get("enforce_local_order"):
            continue
        for actor, fixture, side in (("subject", "object", "near"), ("object", "subject", "far")):
            if (rel[actor] == subject and rel[fixture] == obstacle and rel.get(actor+"_landmark")
                    and rel.get(fixture+"_part") == name):
                frames[side].update(row["frame"] for row in rel.get("source_regions", []))
    if len(frames) != 1:
        return None
    side, witnesses = next(iter(frames.items()))
    if len(witnesses) < 2 or max(witnesses) < min(c["frames"][0] for c in last["crossings"]):
        return None
    return dict(object_part=name, side=side, surface_frames=sorted(witnesses),
                evidence="Repeated source-local surface depth bounds the terminal side of the route.")


def shared_route(scene, events, diagnostics=None, *, relations=()):
    """Assemble mutually compatible, source-supported crossings along one row."""
    entities = {e["id"]: e for e in scene["entities"]}
    eligible = defaultdict(list)
    diagnostics = [] if diagnostics is None else diagnostics
    for phase, event in events:
        if event.get("corridor") or event["side"] not in ("near", "far"):
            continue
        subject, obstacle = (entities[k] for k in (event["subject"], event["object"]))
        state = subject.get("deformation", {})
        shown = np.flatnonzero(subject["renderable"])
        if (obstacle["motion"] == "static" and state.get("ground_normal")
                and state.get("reference_length", 0) > 0 and len(shown) and np.all(np.diff(shown) == 1)):
            eligible[event["subject"], event["object"], event["axis"]].append((phase, event))
    routed, consumed, selected_subjects = [], set(), set()
    for (subject, obstacle, axis), rows in sorted(eligible.items(), key=lambda item: -len(item[1])):
        if subject in selected_subjects:
            continue
        parts = {p["id"]: p for p in entities[obstacle]["parts"]}
        valid = defaultdict(list)
        for phase, event in rows:
            part = parts.get(event["object_part"])
            if part is None:
                continue
            world = np.asarray(entities[obstacle]["entity_to_world"][0]) @ np.asarray(part["canonical_to_entity"])
            up = np.asarray(scene["ground_normal"])
            upright = abs(world[:3, 1] @ up) > .99*np.linalg.norm(world[:3, 1])
            if part["kind"] == "cylinder" and upright and all(k.get("landmark") for k in event["crossings"]):
                valid[event["object_part"]].append((phase, event))
        agreed = {name: evidence for name, evidence in valid.items()
                  if len({event["side"] for _, event in evidence}) == 1}
        if len(agreed) < 2:
            continue
        j = "xyz".index(axis[-1])
        sign = -1 if axis.startswith("-") else 1
        order = sorted(agreed, key=lambda name: sign * parts[name]["canonical_to_entity"][j][3])
        root = np.asarray(entities[obstacle]["entity_to_world"][0])
        forward = root[:3, j]*sign
        up = np.asarray(scene["ground_normal"])
        forward -= (forward @ up)*up
        centers = np.array([root @ np.asarray(parts[name]["canonical_to_entity"])[:, 3] for name in order])
        if np.linalg.norm(forward) < 1e-6 or np.any(np.diff(centers[:, :3] @ forward) <= 1e-5):
            continue
        state = entities[subject]["deformation"]
        orientation = station_direction(entities[subject], forward)
        if orientation is None:
            diagnostics.append(dict(entity=subject, obstacle=obstacle, status="axis_direction_unknown"))
            continue
        stations = state["landmarks"]
        corridor = [dict(object_part=name, side=agreed[name][0][1]["side"],
                         evidence=agreed[name][0][1]["evidence"],
                         crossings=[c for _, e in agreed[name] for c in e["crossings"]],
                         action_ids=list(dict.fromkeys(a for _,e in agreed[name] for a in e.get("action_ids",[]))),
                         action_predicates=list(dict.fromkeys(k for _,e in agreed[name] for k in e.get("action_predicates",[]))))
                    for name in order]
        corridor, rejected = compatible_crossings(corridor, stations, orientation)
        diagnostics.append(dict(entity=subject, obstacle=obstacle, station_sign=orientation,
                                status="candidate" if len(corridor) >= 2 else "insufficient_consistent_gates",
                                rejected=rejected))
        if len(corridor) < 2:
            continue
        anchor = corridor[-1]
        ordered_gates = [*corridor[:-1], {k: v for k, v in anchor.items() if k != "crossings"}]
        exit_gate = terminal_surface_gate(subject, obstacle, parts, root, forward, up, anchor, relations)
        if exit_gate:
            ordered_gates.append(exit_gate)
            diagnostics[-1]["terminal_surface"] = exit_gate
        event = dict(subject=subject, object=obstacle, axis=axis, object_part=anchor["object_part"],
                     side=anchor["side"], evidence=anchor["evidence"], crossings=anchor["crossings"],
                     station_sign=orientation, source_candidate=True,
                     action_ids=anchor["action_ids"],action_predicates=anchor["action_predicates"],
                     corridor=ordered_gates)
        windows = [row["frames"] for gate in corridor for row in gate["crossings"]]
        if exit_gate:
            windows.append([exit_gate['surface_frames'][0], exit_gate['surface_frames'][-1]])
        phase = dict(frames=[min(w[0] for w in windows), max(w[1] for w in windows)],
                     evidence="Named source crossings share the same ordered row of obstacles.", relations=[],
                     passage_events=[event])
        routed.append(phase)
        consumed.update(id(event) for name in order for _, event in agreed[name])
        selected_subjects.add(subject)
    return routed, consumed


def bind_interactions(document, scene, arrays, tracks, *, use_shared_route=True, bindings=None):
    mapping, report = bindings if bindings is not None else bind_members(scene, arrays, tracks)
    route_diagnostics = []
    entities = {entity["id"]: entity for entity in scene["entities"]}
    up = np.asarray(scene.get("ground_normal", [0, 1, 0]), dtype=float)
    up /= np.linalg.norm(up)
    result = deepcopy(document)
    for group in result["groups"]:
        candidates = []
        for phase in group["phases"]:
            verified = []
            for rel in phase["relations"]:
                for key in ("subject", "object"):
                    eid = rel.get(key)
                    part = rel.get(key + "_part")
                    if eid in mapping and part:
                        if part not in mapping[eid]:
                            break
                        rel[key + "_part"] = mapping[eid][part]
                else:
                    verified.append(rel)
            phase["relations"] = verified
            for event in phase.get("passage_events", []):
                eid = event["object"]
                if eid in mapping:
                    part = mapping[eid].get(event["object_part"])
                    if part is None:
                        continue
                    event["object_part"] = part
                order_source_crossings(event, entities, up)
                candidates.append((phase, event))
            phase.pop("passage_events", None)
        source_choices = defaultdict(list)
        for phase, event in candidates:
            key = tuple(event[k] for k in ("subject", "object", "object_part", "axis"))
            source_choices[key].append((phase, event))
        accepted = []
        for key, choices in source_choices.items():
            if len({e["side"] for _, e in choices}) < 2:
                accepted.extend(choices)
                continue
            strengths = [max(c.get("witness_strength", 0) for c in e["crossings"]) for _, e in choices]
            preferred = [choice for choice, strength in zip(choices, strengths) if strength == max(strengths)]
            if len({e["side"] for _, e in preferred}) == 1:
                accepted.extend(preferred)
            route_diagnostics.append(dict(entity=key[0], obstacle=key[1], part=key[2], status="conflicting_source_sides",
                                          choices=[e["side"] for _, e in choices],
                                          frames=sorted({c.get("witness_frame", c["frames"][0])
                                                         for _, e in choices for c in e["crossings"]})))
        candidates = accepted
        relations = [relation for phase in group["phases"] for relation in phase["relations"]]
        routes, consumed = (shared_route(scene, candidates, route_diagnostics, relations=relations)
                            if use_shared_route else ([], set()))
        for phase, event in candidates:
            if id(event) not in consumed:
                phase.setdefault("passage_events", []).append(event)
        usable = [phase for phase in group["phases"] if phase["relations"] or phase.get("passage_events")]
        group["phases"] = usable + routes
    result["groups"] = [g for g in result["groups"] if g["phases"]]
    return result, dict(report, route_diagnostics=route_diagnostics)
