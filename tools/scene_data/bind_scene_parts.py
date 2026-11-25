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
        scores /= counts[:, None].clip(1)
        ids, fitted = linear_sum_assignment(-scores)
        mapping = {}
        for i, j in zip(ids, fitted):
            rivals = np.delete(scores[i], j)
            if scores[i, j] >= .13 and scores[i, j] >= rivals.max(initial=0.) + .025:
                mapping[source[i]] = names[j]
        bindings[eid] = mapping
        report[eid] = dict(mapping=mapping, unbound=sorted(set(source)-mapping.keys()),
                           scores={name: {names[j]: round(float(value), 4) for j, value in enumerate(row)}
                                   for name, row in zip(source, scores)})
    return bindings, report


def shared_route(scene, events):
    """Assemble mutually compatible, source-supported crossings along one row."""
    entities = {e["id"]: e for e in scene["entities"]}
    eligible = defaultdict(list)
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
            part = parts[event["object_part"]]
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
        if len({agreed[name][0][1]["side"] for name in order}) < 2:
            continue
        stations = entities[subject]["deformation"]["landmarks"]
        corridor = []
        for name in order:
            observations = agreed[name]
            samples = {}
            for _, event in observations:
                for cross in event["crossings"]:
                    samples.setdefault(cross["landmark"], cross)
            crosses = sorted(samples.values(), key=lambda row: sum(row["frames"]))
            # Crossing order is timed evidence. Avoid ambiguous tied windows.
            crosses = [row for i, row in enumerate(crosses) if i == 0 or row["frames"][1] > crosses[i-1]["frames"][0]]
            event = observations[0][1]
            corridor.append(dict(object_part=name, side=event["side"], evidence=event["evidence"],
                                 crossings=crosses))
        # Reject inconsistent timing for a repeat observation of the same point.
        timeline = {}
        conflict = False
        for gate in corridor:
            for row in gate["crossings"]:
                landmark = row["landmark"]
                if landmark not in stations or row["frames"][1] <= timeline.get(landmark, -1):
                    conflict = True
                timeline[landmark] = row["frames"][0]
        if conflict:
            continue
        anchor = corridor[-1]
        event = dict(subject=subject, object=obstacle, axis=axis, object_part=anchor["object_part"],
                     side=anchor["side"], evidence=anchor["evidence"], crossings=anchor["crossings"],
                     corridor=[*corridor[:-1], {k: v for k, v in anchor.items() if k != "crossings"}])
        windows = [row["frames"] for gate in corridor for row in gate["crossings"]]
        phase = dict(frames=[min(w[0] for w in windows), max(w[1] for w in windows)],
                     evidence="Named source crossings share the same ordered row of obstacles.", relations=[],
                     passage_events=[event])
        routed.append(phase)
        consumed.update(id(event) for name in order for _, event in agreed[name])
        selected_subjects.add(subject)
    return routed, consumed


def bind_interactions(document, scene, arrays, tracks):
    mapping, report = bind_members(scene, arrays, tracks)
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
                candidates.append((phase, event))
            phase.pop("passage_events", None)
        routes, consumed = shared_route(scene, candidates)
        for phase, event in candidates:
            if id(event) not in consumed:
                phase.setdefault("passage_events", []).append(event)
        usable = [phase for phase in group["phases"] if phase["relations"] or phase.get("passage_events")]
        group["phases"] = usable + routes
    result["groups"] = [g for g in result["groups"] if g["phases"]]
    return result, report
