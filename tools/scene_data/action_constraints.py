"""Track source actions through compilation and final geometry checks."""
from copy import deepcopy

from tools.scene_data.dispatch_compile import evidence, rows


PREDICATES = {
    "projection", "depth_order", "finite_crossing", "clearance", "contact", "order",
}


def normalize_actions(value, entities, references, offered):
    actions, seen = [], set()
    for row in rows(value, 12):
        identifier, subject, reference = (row.get(k) for k in ("id", "subject", "reference"))
        description = row.get("description")
        frames = row.get("frames")
        predicates = row.get("predicates")
        if (not isinstance(identifier, str) or not identifier.isidentifier() or identifier in seen
                or not isinstance(subject, str) or subject not in entities
                or reference is not None and (not isinstance(reference, str) or reference not in references)
                or reference == subject or not isinstance(description, str) or not description.strip()
                or not isinstance(frames, list) or not frames
                or any(type(t) is not int or t not in offered for t in frames)
                or not isinstance(predicates, list)
                or any(not isinstance(k, str) or not k.strip() for k in predicates)
                or not evidence(row)):
            continue
        seen.add(identifier)
        declared = row.get("predicate_references")
        referents = ({key: value for key,value in declared.items() if key in predicates
                      and (value is None or isinstance(value,str) and value in references and value!=subject)}
                     if isinstance(declared,dict) else {})
        actions.append(dict(id=identifier, subject=subject, reference=reference,
                            description=description.strip()[:300], frames=sorted(set(frames)), predicate_references=referents,
                            predicates=list(dict.fromkeys(k[:70] for k in predicates[:10])), evidence=evidence(row),
                            required=row.get("required") is True))
    return actions


def reference_for(action, kind):
    default = None if kind == "projection" else action["reference"]
    return action.get("predicate_references", {}).get(kind, default)


def covers(action, subject, reference, frames, kind):
    target = reference_for(action,kind)
    return (kind in action["predicates"] and subject == action["subject"]
            and (target is None or target == reference)
            and min(frames) <= action["frames"][-1] and max(frames) >= action["frames"][0])


RELATION_PREDICATES = {
    "occludes": "depth_order", "in_front_of": "depth_order",
    "supported_by": "contact", "traverses": "finite_crossing",
}


def relation_witnesses(action, relation, frames):
    """Match the subject, reference and witnessed frames after geometry rebinding."""
    relation_type = relation.get("kind")
    predicate = RELATION_PREDICATES.get(relation_type)
    if predicate is None or (relation.get("basis") != "observed" and relation_type != "traverses"):
        return []
    pair = relation.get("subject"), relation.get("reference_structure", relation.get("object"))
    if None in pair:
        return []
    pairs = [pair, pair[::-1]] if relation_type == "occludes" else [pair]
    if not frames or not any(covers(action, a, b, frames, predicate) for a, b in pairs):
        return []
    if relation_type == "traverses":
        return frames
    first, last = action["frames"][0], action["frames"][-1]
    return [t for t in relation.get("evidence_frames", ()) if first <= t <= last]


def order_witness_in_action(location, action):
    first, last = action["frames"][0], action["frames"][-1]
    witness = location.get("witness_frame")
    if witness is not None:
        return first <= witness <= last
    window = location.get("frames")
    return bool(window and window[0] <= last and window[-1] >= first)


def build_ledger(actions, phases, spatial, finite, missing):
    """Bind existing constraints and proposed finite geometry to an action ID."""
    result = []
    # Repopulate generated tags after the underlying relations have been rebound.
    for phase in phases:
        for relation in phase["relations"]:
            if relation["kind"] in RELATION_PREDICATES:
                relation.pop("action_ids", None)
    for action in actions:
        items, observed = {}, {}
        identifier = action["id"]

        def record(kind, constraint, link):
            items.setdefault(kind, []).append(constraint)
            observed.setdefault(kind, []).append(link)

        for phase in phases:
            for rel in phase["relations"]:
                frames = relation_witnesses(action, rel, phase["frames"])
                if frames:
                    rel.setdefault("action_ids", []).append(identifier)
                    record(RELATION_PREDICATES[rel["kind"]], "relation", dict(frames=frames, kind=rel["kind"]))
            for event in phase.get("passage_events", []):
                # An unbracketed side observation is evidence of order at a frame.
                tags = ["depth_order"] if all(c.get("side_only") for c in event["crossings"]) else [
                    "finite_crossing", "clearance", "order"]
                for kind in tags:
                    if kind == "order" and not any(
                            order_witness_in_action(loc, action) for loc in event["crossings"]
                            if not loc.get("side_only")):
                        continue
                    if covers(action, event["subject"], event["object"], phase["frames"], kind):
                        if identifier not in event.get("action_ids", []):
                            event.setdefault("action_ids", []).append(identifier)
                        if kind not in event.get("action_predicates", []):
                            event.setdefault("action_predicates", []).append(kind)
                        record(kind, "passage", dict(frames=phase["frames"], member=event["object_part"]))
        for entity in spatial:
            for track in entity.get("facing_tracks", ()):
                if identifier in track["action_ids"] and covers(
                        action, entity["id"], None, track["frames"], "projection"):
                    record("projection", "facing_track", dict(frames=[s["frame"] for s in track["samples"]],
                                                                 measures=["source_visible_facing"]))
            for track in entity.get("image_tracks", ()):
                if identifier in track["action_ids"] and covers(
                        action, entity["id"], None, track["frames"], "projection"):
                    record("projection", "image_track", dict(frames=[s["frame"] for s in track["samples"]],
                                                               measures=track["measures"]))
            for crop in entity.get("continuous_crop_spans", []):
                if covers(action, entity["id"], None, crop["frames"], "projection"):
                    if identifier not in crop.get("action_ids", []):
                        crop.setdefault("action_ids", []).append(identifier)
                    record("projection", "crop", dict(frames=crop["frames"], side=crop["side"]))
            for gap in entity.get("unseen_intervals", ()):
                for transition in ("disappearance", "reappearance"):
                    event = gap.get(transition)
                    if not event or not event.get("samples"):
                        continue
                    frames = [row["frame"] for row in event["samples"]]
                    references = (event.get("occluders") or [event.get("occluder")])
                    if any(covers(action, entity["id"], reference, frames, "projection") for reference in references):
                        if identifier not in event.get("action_ids", []):
                            event.setdefault("action_ids", []).append(identifier)
                        record("projection", transition, dict(frames=[min(frames), max(frames)],
                                                              occluders=[ref for ref in references if ref]))

        if identifier in finite:
            for kind in set(action["predicates"]) & {"finite_crossing", "clearance", "order"}:
                record(kind, "pending_geometry", dict(
                    frames=[row["frame"] for row in finite[identifier]["views"]],
                    kind="source_boundary_endpoints"))
        coverage = {}
        for kind in action["predicates"] or ["geometry_unspecified"]:
            reason = missing.get(identifier, {}).get(kind, "no_source_bound_constraint")
            bindings = items.get(kind, [])
            status = ("awaiting_geometry" if "pending_geometry" in bindings else
                      "compiled" if bindings else "evidence_insufficient")
            if kind not in PREDICATES:
                status = "unsupported"
                reason = ("no_geometry_predicates_nominated" if kind == "geometry_unspecified"
                          else "geometry_predicate_not_registered")
            coverage[kind] = dict(status=status, constraints=bindings, source=observed.get(kind, []))
            if not bindings:
                coverage[kind]["reason"] = reason
        result.append(dict(action, coverage=coverage))
    return result


def rebuild_ledger(spatial, groups):
    """Refresh action coverage after replacing or rebinding geometric relations."""
    ledger = spatial.get("action_ledger")
    if not ledger:
        return
    missing = {action["id"]: {kind: item["reason"] for kind, item in action["coverage"].items()
                             if "reason" in item} for action in ledger}
    phases = [phase for group in groups for phase in group["phases"]]
    spatial["action_ledger"] = build_ledger(
        ledger, phases, spatial["entities"], spatial.get("finite_observations", {}), missing)


def verify_actions(ledger, events, finite_report):
    result = deepcopy(ledger)
    for action in result:
        identifier = action["id"]
        rows_for_action = [row for row in events if identifier in row["event"].get("action_ids", [])]
        resolved = finite_report.get(identifier, {})
        gate_order = {}
        for kind, item in action["coverage"].items():
            checks = []
            if kind == "projection":
                # Rebind older compilations to the source crop events that
                # actually reached the renderer, using the predicate's reference.
                projections = []
                for row in events:
                    event = row["event"]
                    if row["kind"] == "continuous_crop" and covers(
                            action, row["entity"], None, event["frames"], kind):
                        projections.append((row, "crop", dict(frames=event["frames"], side=event["side"])))
                    elif row["kind"] in ("disappearance", "reappearance") and row["frames"]:
                        frames = [sample["frame"] for sample in row["frames"]]
                        references = event.get("occluders") or [event.get("occluder")]
                        if any(covers(action, row["entity"], ref, frames, kind) for ref in references):
                            projections.append((row, row["kind"], dict(
                                frames=[min(frames), max(frames)], occluders=[ref for ref in references if ref])))
                if projections:
                    bound = {kind for _, kind, _ in projections}
                    links = [(key, source) for key, source in zip(item["constraints"], item.get("source", []))
                             if key not in bound]
                    links.extend((key, source) for _, key, source in projections)
                    item["constraints"] = [key for key, _ in links]
                    item["source"] = [source for _, source in links]
                    item.pop("reason", None)
                    checks.extend(sample["matches"] for row, _, _ in projections
                                  for sample in row["frames"] if "matches" in sample)
            for row in rows_for_action:
                event = row["event"]
                if kind == "projection" and row["kind"] in ("image_track", "facing_track"):
                    checks.extend(f["matches"] for f in row["frames"])
                    checks.extend(f["matches"] for f in row["changes"])
                elif RELATION_PREDICATES.get(row["kind"]) == kind and "relation" in item["constraints"]:
                    frames = [f["frame"] for f in row["frames"]]
                    relevant = relation_witnesses(action, event, frames)
                    if not relevant:
                        continue
                    if kind == "depth_order":
                        for f in row["frames"]:
                            if f["frame"] not in relevant:
                                continue
                            overlap = f.get("source_region_overlap", f.get("projected_overlap", 0))
                            front = f.get("source_region_subject_in_front", f.get("subject_in_front", 0))
                            checks.append(overlap > 0 and front * 2 >= overlap)
                    elif kind == "contact":
                        checks.extend(f["matches"] for f in row["frames"] if f["frame"] in relevant)
                    else:
                        distances = [frame["signed_distance"] for frame in row["frames"]]
                        checks.append(bool(distances and distances[0] < 0 < distances[-1] and
                                           all(frame.get("within_opening") is True for frame in row["frames"]
                                               if frame.get("crossing_sample")) and
                                           any(frame.get("crossing_sample") for frame in row["frames"])))
                elif row["kind"] == "passage" and kind in event.get("action_predicates", ()):
                    crossings = [c for c in row["crossings"] if not c["location"].get("side_only")]
                    if kind == "order":
                        if not covers(action, event.get("subject"), event.get("object"), action["frames"], kind):
                            continue
                        crossings = [c for c in crossings if order_witness_in_action(c["location"], action)]
                    hits = [[h for h in c["hits"] if h.get("side_matches") is not False
                             and h.get("within_span") is not False
                             and (kind != "order" or action["frames"][0] <= h["frame"] <= action["frames"][-1])]
                            for c in crossings]
                    if kind in ("finite_crossing", "clearance"):
                        if kind == "finite_crossing":
                            checks.extend(bool(h) for h in hits)
                        else:
                            checks.extend(any(h.get("clearance_radii", 0) >= -.05 for h in group)
                                          for group in hits)
                        first, last = action["frames"][0], action["frames"][-1]
                        if row.get("solid_sweep"):
                            checks.extend(sample["penetration"] <= .025 for sample in row["solid_sweep"]
                                          if first <= sample["frames"][0] <= sample["frames"][-1] <= last)
                        elif kind == "clearance" and "sampled_penetration" in row:
                            checks.append(row["sampled_penetration"] <= .025)
                    elif kind == "order":
                        if len(hits) >= 2:
                            checks.append(all(hits) and all(a[0]["frame"] < b[0]["frame"]
                                                           for a, b in zip(hits, hits[1:])))
                        for crossing, found in zip(crossings,hits):
                            name = crossing["location"].get("landmark")
                            if name and "gate_position" in row:
                                key = (event["object"],event["axis"],name)
                                gate_order.setdefault(key, {})[row["gate_position"]] = found
            if kind == "order":
                for gates in gate_order.values():
                    ordered = [hits for _,hits in sorted(gates.items())]
                    if len(ordered) >= 2:
                        checks.append(all(ordered) and all(a[0]["frame"] < b[0]["frame"]
                                                           for a,b in zip(ordered,ordered[1:])))
            if resolved and "pending_geometry" in item["constraints"]:
                item["geometry"] = resolved
            if resolved.get("status") == "unresolved" and "pending_geometry" in item["constraints"]:
                item.update(status="evidence_insufficient", reason=resolved["reason"])
            elif checks:
                item.update(status="verified" if all(checks) else "failed", checks=len(checks))
            elif item["constraints"]:
                item.update(status="not_verified", reason="no_rendered_check")
        states = {item["status"] for item in action["coverage"].values()}
        action["status"] = ("verified" if states == {"verified"} else "failed" if "failed" in states
                            else "incomplete")
    return result


def refill_predicates(action):
    return {kind for kind in ("finite_crossing", "contact", "projection", "depth_order")
            if action["coverage"].get(kind, {}).get("status") == "evidence_insufficient"
            and (reference_for(action, kind) is None if kind == "projection" else reference_for(action, kind))}


def refill_needed(actions):
    return any(action["required"] and refill_predicates(action) for action in actions)


def finite_observations(actions, dispatch, spatial, shapes, masks, missing):
    """Bind barrier endpoints and independently visible body stations to source frames."""
    import numpy as np

    by_id = {entity["id"]: entity for entity in spatial}
    structures = {shape["entity"]: shape for shape in shapes}
    finite = {}
    grouped = {}
    for row in rows(dispatch.doc.get("finite_observations"), 12):
        identifier = row.get("action")
        if isinstance(identifier, str):
            grouped.setdefault(identifier, []).append(row)
    for action in actions:
        identifier, subject, obstacle = action["id"], action["subject"], reference_for(action,"finite_crossing")
        kinds = set(action["predicates"]) & {"finite_crossing", "clearance", "order"}
        if "finite_crossing" not in kinds or not grouped.get(identifier):
            continue
        actor = by_id.get(subject, {})
        body = actor.get("axis_bend", {}).get("landmarks", {})
        rigid_parts = {part["id"] for part in actor.get("rigid_pose", {}).get("parts", [])}
        if actor.get("kind") == "box" and not actor.get("axis_bend") and not rigid_parts:
            rigid_parts = {"occupancy"}
        shape = structures.get(obstacle)
        reason = "missing_supported_subject_or_obstacle"
        if not shape or len(shape["parts"]) != 1 or not (body or rigid_parts) or subject not in masks:
            missing[identifier] = dict.fromkeys(kinds, reason)
            continue
        views, brackets = {}, {}
        # Keep the original scene and reject conflicting guesses about an endpoint.
        for row in grouped[identifier]:
            if row.get("obstacle") != obstacle or not evidence(row):
                continue
            for view in rows(row.get("views"), 12):
                t = view.get("frame")
                points = dispatch.points(t, view.get("ends"), 2, 2)
                if points is None or np.linalg.norm(points[1]-points[0]) < .02:
                    continue
                width = view.get("thickness")
                thickness = (float(width) if type(width) in (float, int) and .002 <= width <= .07
                             else None)
                views.setdefault(t, dict(frame=t, ends=points.tolist(), thickness=thickness,
                                         evidence=evidence(view) or evidence(row)))
            for sample in rows(row.get("stations"), 12):
                name, part = sample.get("landmark"), sample.get("part")
                if isinstance(name,str) and name in body and part is None:
                    location = dict(landmark=name)
                elif isinstance(part,str) and part in rigid_parts and not body and name is None:
                    location = dict(part=part)
                else:
                    continue
                if not evidence(sample):
                    continue
                target = name or part
                pair = []
                for key in ("before", "after"):
                    mark = sample.get(key)
                    if not isinstance(mark, dict):
                        break
                    t = mark.get("frame")
                    point = dispatch.point(t, mark.get("point"))
                    if (point is None or not action["frames"][0]-5 <= t <= action["frames"][-1]+5
                            or not dispatch.near_mask(point[None], masks[subject][t])):
                        break
                    pair.append(dict(frame=t, point=point.tolist()))
                if len(pair) == 2 and pair[0]["frame"] < pair[1]["frame"]:
                    key = (pair[1]["frame"]-pair[0]["frame"], pair[0]["frame"])
                    if target not in brackets or key < brackets[target][0]:
                        brackets[target] = key, dict(location,samples=pair,evidence=evidence(sample))
        if len(views) < 2 or not brackets:
            reason = "insufficient_barrier_endpoint_views" if len(views) < 2 else "no_visible_station_bracket"
            missing[identifier] = dict.fromkeys(kinds, reason)
            continue
        ordered = sorted((row for _, row in brackets.values()),
                         key=lambda row: sum(v["frame"] for v in row["samples"]))
        finite[identifier] = dict(action=identifier, subject=subject, obstacle=obstacle,
                                  views=[views[t] for t in sorted(views)], stations=ordered,
                                  predicates=[k for k in action["predicates"] if k in kinds],
                                  evidence=action["evidence"])
    return finite


def resolve_finite(scene, arrays, document, proposals):
    """Resolve evidence after camera fitting. Failed proposals stay in the ledger."""
    import numpy as np

    from scene_baseline.finite_barrier import reconstruct
    from scene_baseline.scene import validate_scene

    result, interactions = deepcopy(scene), deepcopy(document)
    entities = {entity["id"]: entity for entity in result["entities"]}
    originals = {entity["id"]: entity for entity in scene["entities"]}
    geometry, reports = {}, {}
    for identifier, proposal in proposals.items():
        subject, obstacle = proposal["subject"], proposal["obstacle"]
        actor, original = entities.get(subject), originals.get(obstacle)
        group = next((group for group in interactions["groups"]
                      if any(m["entity"] == subject and "root" in m["adjust"] for m in group["members"])), None)
        if (not actor or not original or not group or original["motion"] != "static"
                or len(original["parts"]) != 1
                or not (actor["motion"] == "rigid" or actor.get("deformation", {}).get("landmarks"))):
            reports[identifier] = dict(status="unresolved",reason="missing_fitted_geometry")
            continue
        if obstacle in geometry:
            reports[identifier] = dict(status="unresolved",reason="competing_boundary_for_same_obstacle")
            continue
        rail, report = reconstruct(original,proposal["views"],arrays,scene["ground_normal"])
        reports[identifier] = report
        if rail is None:
            continue
        first = min(row["samples"][0]["frame"] for row in proposal["stations"])
        last = max(row["samples"][1]["frame"] for row in proposal["stations"])
        pose = np.asarray(rail["entity_to_world"][0])
        # Use the signed motion along the recovered normal. A 2D overlap alone
        # cannot determine the traversal direction.
        centers = np.asarray(actor["entity_to_world"])[:, :3,3]
        delta = centers[max(0,first-2):min(len(centers),last+3)] @ pose[:3,2]
        times = np.arange(len(delta))
        travel = float(np.polyfit(times,delta,1)[0] * max(1,len(times)-1))
        if abs(travel) < .05*report["span"]:
            reports[identifier] = dict(report,status="unresolved",reason="crossing_direction_ambiguous")
            continue
        names = actor.get("deformation", {}).get("landmarks", {})
        actor_parts = {part["id"] for part in actor["parts"]}
        crossings = []
        for row in proposal["stations"]:
            frames = [mark["frame"] for mark in row["samples"]]
            if row.get("landmark") in names and "occupancy" in actor_parts:
                crossings.append(dict(part="occupancy",landmark=row["landmark"],frames=frames))
            elif actor["motion"]=="rigid" and row.get("part") in actor_parts:
                crossings.append(dict(part=row["part"],anchor=[0,0,0],frames=frames))
        if len(crossings) != len(proposal["stations"]):
            reports[identifier] = dict(report,status="unresolved",reason="source_stations_do_not_bind_fitted_parts")
            continue
        if any(a["frames"][0] >= b["frames"][1] for a,b in zip(crossings,crossings[1:])):
            reports[identifier] = dict(report,status="unresolved",reason="station_windows_conflict")
            continue
        event = dict(subject=subject,object=obstacle,object_part=rail["parts"][0]["id"],
                     axis="z" if travel>0 else "-z", side="above", finite_span=True,
                     crossings=crossings, action_ids=[identifier],
                     action_predicates=proposal["predicates"], evidence=proposal["evidence"])
        group["phases"].append(dict(frames=[first,last],evidence=event["evidence"],
                                    relations=[],passage_events=[event]))
        if names:
            tracked = list(actor["deformation"].get("track_keys", []))
            existing = {(key["frame"],name) for key in tracked for name in key["landmarks"]}
            for row in proposal["stations"]:
                name = row["landmark"]
                for sample in row["samples"]:
                    t = sample["frame"]
                    if (t,name) not in existing:
                        tracked.append(dict(frame=t,landmarks=[name],stations=[names[name]["station"]],
                                            points=[sample["point"]], evidence=row["evidence"]))
                        existing.add((t,name))
            actor["deformation"]["track_keys"] = sorted(tracked,key=lambda key:key["frame"])
        geometry[obstacle] = rail
        report["status"] = "compiled"
        report["station_windows"] = crossings
    result["entities"] = [geometry.get(row["id"],row) for row in result["entities"]]
    for group in interactions["groups"]:
        group["phases"] = [phase for phase in group["phases"] if phase["relations"] or phase.get("passage_events")]
    interactions["groups"] = [group for group in interactions["groups"] if group["phases"]]
    validate_scene(result, len(arrays["depth"]))
    return result, interactions, reports
