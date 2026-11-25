"""Rebind source-local interactions after calibrating a static repeated structure."""
from collections import defaultdict
from copy import deepcopy

import numpy as np

from scene_baseline.structure_refinement import polygon_mask, project
from tools.scene_data.inspect_members import segment
from tools.scene_data.observation_timeline import relation_timeline
from tools.scene_data.observed_passages import observed_passages


def horizontal_at(axis, y):
    return axis[0, 0] + (y-axis[0, 1]) * (axis[1, 0]-axis[0, 0]) / (axis[1, 1]-axis[0, 1])


def verify_axis(rgb, excluded, axis, gate, width, hints=()):
    """Locate a narrow RGB ridge around a projected proposal in visible source pixels."""
    h, w = excluded.shape
    lo, hi = np.clip(axis[:, 1], 0, h-1)
    if hi-lo < 18:
        return None
    y = np.rint(np.linspace(lo, hi, 64)).astype(int)
    base = horizontal_at(axis, y)
    offsets = np.arange(-gate, gate+1)
    widths = np.unique(np.clip(np.rint(width*np.array([.4, .65, 1., 1.4])), 2, 24)).astype(int)
    if hints:
        allowed = np.zeros(len(offsets), bool)
        for polygon in hints:
            center = polygon.mean(0)
            tolerance = max(4., np.ptp(polygon[:,0])*.6)
            allowed |= abs(horizontal_at(axis, center[1])+offsets-center[0]) <= tolerance
        offsets = offsets[allowed]
        if not len(offsets):
            return None
    x = np.rint(base[None, None, None, :] + offsets[:, None, None, None]
                + widths[None, :, None, None] * np.array([-1, 0, 1])[None, None, :, None]).astype(int)
    inside = ((0 <= x) & (x < w)).all(axis=2)
    x = x.clip(0, w-1)
    valid = inside & ~excluded[y, x].any(axis=2)
    left, middle, right = np.moveaxis(rgb[y, x], 2, 0)
    contrast = np.minimum(np.linalg.norm(middle-left, axis=-1), np.linalg.norm(middle-right, axis=-1))
    support = valid & (contrast >= .10)
    # Require an extended visible ridge; a single strong feature is insufficient.
    strength = (np.minimum(contrast, .6) * valid).mean(axis=-1)
    strength[support.sum(axis=-1) < 9] = 0.
    strength -= .025 * abs(offsets[:, None])/max(gate,1)
    i, j = np.unravel_index(strength.argmax(), strength.shape)
    if strength[i,j] < .035:
        return None
    # Reject a comparably strong, spatially separated ridge in the same search band.
    other = abs(offsets-offsets[i]) > max(4, widths[j]*1.5)
    if other.any() and strength[other].max() >= .94*strength[i,j]:
        return None
    center = axis + [offsets[i], 0.]
    return center, max(3., min(float(widths[j])*.8, width*1.2)), int(support[i,j].sum())


def verified_routes(document, tracks, bindings, specs):
    """Build source axes under distinct aliases for physically verified members."""
    if not any(spec.get("verified_inventory") for spec in specs.values()):
        return document, tracks, bindings, specs, {}
    document = deepcopy(document)
    route_tracks = deepcopy(tracks)
    route_bindings = deepcopy(bindings)
    route_specs = dict(specs)
    aliases = {}
    replaced = {}
    for eid, spec in specs.items():
        rows = spec.get("verified_inventory", ())
        if not rows or eid not in route_bindings:
            continue
        names = sorted({row["member"] for row in rows})
        mapping = route_bindings[eid]
        stale = {key for key, part in mapping.items() if part in names}
        # A complete independent inventory invalidates old strip identities
        # even when a displaced strip had no final geometry correspondence.
        if spec.get("inventory_complete"):
            stale.update(mapping)
            stale.update(part["id"] for part in spec.get("parts", ()))
            stale.update(row["id"] for frame in route_tracks[eid].values() for row in frame)
        replaced[eid] = stale
        verified = {part: f"verified:{part}" for part in names}
        aliases[eid] = {name: part for part, name in verified.items()}
        route_bindings[eid] = {key: part for key, part in mapping.items() if key not in stale}
        route_bindings[eid].update(aliases[eid])
        frames = route_tracks[eid]
        for frame in frames:
            frames[frame] = [row for row in frames[frame] if row["id"] not in stale]
        marks = [dict(row, member=verified[row["member"]]) for row in rows]
        for row in marks:
            top, bottom = np.asarray(row["axis"])
            # Only the axis anchors propagation. Its placeholder width is
            # replaced by RGB-supported width when checking a local patch.
            pad = np.array([.003, 0.])
            polygon = np.clip([top-pad, top+pad, bottom+pad, bottom-pad], 0, 1)
            frames.setdefault(str(row["frame"]), []).append(
                dict(id=row["member"], polygon=polygon.tolist()))
        route_specs[eid] = dict(spec, member_evidence=[
            *[row for row in spec["member_evidence"] if row["member"] not in stale], *marks])
    for group in document["groups"]:
        for phase in group["phases"]:
            for relation in phase["relations"]:
                if (relation["kind"] != "occludes" or not relation.get("enforce_local_order")
                        or not relation.get("source_regions")):
                    continue
                for role in ("subject", "object"):
                    if relation.get(f"{role}_part") in replaced.get(relation[role], ()):
                        relation.pop(f"{role}_part")
            if "passage_events" in phase:
                phase["passage_events"] = [
                    event for event in phase["passage_events"]
                    if not (event.get("source_candidate") and
                            event["object_part"] in replaced.get(event["object"], ()))]
    return document, route_tracks, route_bindings, route_specs, aliases


def project_tracks(scene, arrays, original, bindings, specs, wanted, hints, excluded):
    """Project bound static members, then verify their traces in the source image."""
    h, w = arrays["depth"].shape[1:]
    wh = np.array([w,h])
    entities = {entity["id"]: entity for entity in scene["entities"]}
    confirmed = {}
    for eid, needed in wanted.items():
        tracks = original[eid]
        members = bindings.get(eid, {})
        entity = entities.get(eid)
        if not entity or entity["motion"] != "static" or not members:
            continue
        parts = {p["id"]: p for p in entity["parts"]}
        inverse = {value: key for key, value in members.items()}
        fitted = {inverse[key]: np.asarray(entity["entity_to_world"][0]) @ np.asarray(part["canonical_to_entity"])
                  for key, part in parts.items() if key in inverse and part["kind"] in ("cylinder", "box")}
        if len(fitted) < 2:
            continue
        def axis_at(key, t):
            matrix = fitted[key]
            return project(matrix[:3,3] + np.array([[.5],[-.5]])*matrix[:3,1], arrays, t) + .5
        marks = defaultdict(list)
        for row in specs.get(eid, {}).get("member_evidence", []):
            marks[row["member"]].append((row["frame"],np.asarray(row["axis"])*wh))
        anchors, widths = {}, defaultdict(list)
        for t, rows in tracks.items():
            for row in rows:
                key = row["id"]
                if key not in fitted:
                    continue
                quad = np.asarray(row["polygon"])*wh
                widths[key].append(np.median([abs(quad[1,0]-quad[0,0]),abs(quad[2,0]-quad[3,0])]))
                if key not in marks and (key not in anchors or int(t)>anchors[key][0][0]):
                    anchors[key] = [(int(t),segment(row["polygon"])*wh)]
        anchors.update(marks)
        frames = {}
        for t in sorted(needed):
            axes = {key: axis_at(key,t) for key in fitted}
            rgb = np.asarray(arrays["rgb"][t],dtype=np.float32)
            proposals = {}
            for key, axis in axes.items():
                if axis[1,1]-axis[0,1] < 18 or key not in anchors:
                    continue
                reference_t, reference_axis = min(anchors[key],key=lambda row: abs(row[0]-t))
                projected = axis_at(key,reference_t)
                if projected[1,1]-projected[0,1] < 18 or reference_axis[1,1]-reference_axis[0,1] < 18:
                    continue
                # Carry the source-to-projection residual with the calibrated camera
                # instead of extending a 2D extrapolation from overview corners.
                sample_y = np.clip(axis[:,1], 0, h)
                axis = np.column_stack([horizontal_at(axis,sample_y)
                                        + horizontal_at(reference_axis,sample_y)
                                        - horizontal_at(projected,sample_y),sample_y])
                proposals[key] = axis
            if len(proposals) < 2:
                continue
            patch_hints = defaultdict(list)
            for polygon in hints.get((eid,t), []):
                center = polygon.mean(0)
                ranking = sorted((abs(horizontal_at(axis,center[1])-center[0]), key)
                                 for key,axis in proposals.items())
                if ranking[0][0] < min(.06*w, .4*ranking[1][0]):
                    patch_hints[ranking[0][1]].append(polygon)
            for key,axis in proposals.items():
                mid = axis.mean(0)
                spacing = min(abs(mid[0]-horizontal_at(value,mid[1]))
                              for k,value in proposals.items() if k!=key)
                width = float(np.median(widths[key])) if widths[key] else 6.
                search = int(np.clip(.3*spacing, 4, .06*w))
                result = verify_axis(rgb,excluded[t],axis,search,width,patch_hints[key])
                if result is None:
                    continue
                axis, half_width, support = result
                top,bottom=axis
                polygon = np.array([top-[half_width,0],top+[half_width,0],
                                    bottom+[half_width,0],bottom-[half_width,0]]) / wh
                frames.setdefault(t,[]).append(dict(id=key, polygon=np.clip(polygon,0,1).tolist(),
                                                     visible_ridge_samples=support))
            if t in frames:
                # Match the original member order so the passage direction's
                # sign remains independent of which members were visible.
                index = {name: i for i, name in enumerate(fitted)}
                frames[t].sort(key=lambda row:index[row["id"]])
        confirmed[eid]=frames
    return confirmed


def identify_member(region, candidates, h, w, verified=()):
    target = polygon_mask(region, h, w)
    if not target.any():
        return None
    height = np.flatnonzero(target.any(axis=1))
    band = slice(height[0], height[-1] + 1)
    area = target.sum()
    overlaps = []
    for row in candidates:
        member = polygon_mask(row["polygon"], h, w)
        intersection = target & member
        score = intersection.sum() / area
        if row["id"] in verified:
            segment_area = member[band].sum()
            # A thin member can lie inside a larger occlusion annotation.
            # Require support over its length inside the annotation band.
            coverage = intersection.any(axis=1).sum() / len(height)
            if segment_area and coverage >= .7:
                score = max(score, intersection.sum() / segment_area)
        overlaps.append((score, row["id"]))
    overlaps.sort(reverse=True)
    if not overlaps or overlaps[0][0] < .35:
        return None
    if len(overlaps)>1 and overlaps[0][0]-overlaps[1][0] < .15:
        return None
    return overlaps[0][1]


def recover(document, spatial, scene, arrays, tracks, bindings, member_specs, excluded):
    """Attach late occlusion patches to verified members and rebuild missing passages."""
    wanted, hints = defaultdict(set), defaultdict(list)
    timeline = spatial.get("entities", [])
    frames_by_actor = {entity["id"]: {key["frame"] for key in entity.get("axis_bend", {}).get("track_keys", [])}
                       for entity in timeline}
    for group in document["groups"]:
        for phase in group["phases"]:
            for rel in phase["relations"]:
                if rel["kind"] != "occludes" or not rel.get("enforce_local_order"):
                    continue
                for side, other in (("subject","object"),("object","subject")):
                    eid = rel[side]
                    if eid in tracks and not rel.get(side+"_part"):
                        for region in rel.get("source_regions", []):
                            t = region["frame"]
                            wanted[eid].add(t)
                            hints[eid,t].append(np.asarray(region["polygon"])*[excluded.shape[2],excluded.shape[1]])
                        wanted[eid].update(frames_by_actor.get(rel[other], ()))
    patches = project_tracks(scene, arrays, tracks, bindings, member_specs, wanted, hints, excluded)
    h, w = excluded.shape[1:]
    result, resolved, unresolved, passages = deepcopy(document), [], [], []
    for group in result["groups"]:
        extra, group_resolved = [], []
        for phase in group["phases"]:
            for rel in phase["relations"]:
                if rel["kind"] != "occludes" or not rel.get("enforce_local_order"):
                    continue
                for side in ("subject","object"):
                    eid=rel[side]
                    if eid not in patches or rel.get(side+"_part"):
                        continue
                    for region in rel.get("source_regions", []):
                        t=region["frame"]
                        verified = {row["member"] for row in member_specs.get(eid, {}).get("member_evidence", ())
                                    if row["member"].startswith("verified:")}
                        chosen = identify_member(region["polygon"], patches[eid].get(t, []), h, w, verified)
                        info=dict(entity=eid,frame=t,role=side,part=chosen)
                        if chosen is None:
                            unresolved.append(info)
                            continue
                        group_resolved.append(info)
                        local=dict(rel, **{side+"_part":chosen}, evidence_frames=[t],source_regions=[region])
                        # A named part covers another named part in the verified patch.
                        # Require both surfaces there, in addition to ordinal depth.
                        other = "object" if side == "subject" else "subject"
                        if chosen in verified and local.get(other+"_part") and local.get(other+"_landmark"):
                            local["require_overlap"] = True
                        extra.append(dict(frames=[t,t],evidence=local["evidence"],relations=[local]))
                        rel["evidence_frames"]=[k for k in rel["evidence_frames"] if k!=t]
                    rel["source_regions"]=[r for r in rel.get("source_regions",[]) if r["frame"] in rel["evidence_frames"]]
            phase["relations"]=[rel for rel in phase["relations"]
                                if rel["kind"]!="occludes" or not rel.get("enforce_local_order")
                                or rel.get("evidence_frames")]
        if not extra:
            continue
        resolved.extend(group_resolved)
        group["phases"].extend(extra)
        _, relations = relation_timeline(group["phases"], len(excluded))
        current = {(e["subject"],e["object"],e["object_part"],e["axis"],e["side"],c["landmark"])
                   for phase in group["phases"] for e in phase.get("passage_events",[])
                   if e.get("source_candidate") for c in e["crossings"]}
        combined = {eid:{int(t):rows for t,rows in frames.items()} for eid,frames in tracks.items()}
        part_order = {entity["id"]: {p["id"]: i for i,p in enumerate(entity["parts"])}
                      for entity in scene["entities"] if entity["id"] in patches}
        for eid, frames in patches.items():
            order = sorted(bindings[eid], key=lambda key: part_order[eid][bindings[eid][key]])
            for t,rows in frames.items():
                # Source-confirmed tracks replace their own estimated strips.
                old = {r["id"]:r for r in combined[eid].get(t,[])}
                old.update({r["id"]:r for r in rows})
                combined[eid][t] = [old[key] for key in order if key in old]
        allocated = {(m["entity"]) for m in group["members"]}
        late={(row["entity"],row["part"],row["frame"]) for row in group_resolved}
        for phase in observed_passages(timeline, combined, relations, allow_side_only=late):
            event = phase["passage_events"][0]
            key=tuple(event[k] for k in ("subject","object","object_part","axis","side"))
            if event["subject"] not in allocated:
                continue
            event["crossings"]=[c for c in event["crossings"]
                                if (*key,c["landmark"]) not in current
                                and (event["object"],event["object_part"],c["witness_frame"]) in late]
            if event["crossings"]:
                phase["frames"]=[min(c["frames"][0] for c in event["crossings"]),
                                 max(c["frames"][1] for c in event["crossings"])]
                group["phases"].append(phase)
                passages.append(event)
        group["phases"]=[p for p in group["phases"] if p["relations"] or p.get("passage_events")]
    return result, dict(resolved=resolved, unresolved=unresolved, passages=passages,
                        confirmed_tracks={key:{t:rows for t,rows in value.items()} for key,value in patches.items()})
