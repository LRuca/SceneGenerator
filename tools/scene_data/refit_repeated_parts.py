"""Refine repeated static member locations against their source tracks."""
from copy import deepcopy

import numpy as np
from scipy.optimize import least_squares

from scene_baseline.member_geometry import consistent_axes, match_inventory
from scene_baseline.storage import new_run, reference, write_json


def consistent_strips(entity, arrays, frames):
    """Use projected strips as a proposal, subject to static multi-view agreement."""
    names = {part["id"] for part in entity["parts"]}
    rows = []
    for frame, strips in frames.items():
        for strip in strips:
            if strip["id"] not in names:
                continue
            polygon = np.asarray(strip["polygon"])
            axis = np.stack((polygon[:2].mean(0), polygon[2:].mean(0)))
            if np.ptp(axis[:, 1]) > .025 and np.ptp(polygon[:, 0]) > 0:
                rows.append(dict(frame=int(frame), member=strip["id"], axis=axis, strip=strip))
    result = {}
    for row in consistent_axes(entity, arrays, rows):
        result.setdefault(str(row["frame"]), []).append(row["strip"])
    return result


def refine_members(entity, arrays, frames, axis=0):
    """Keep the fitted row frame and fit ordered offsets along its length."""
    parts = entity["parts"]
    names = [p["id"] for p in parts]
    centers = np.stack([np.asarray(p["canonical_to_entity"]) for p in parts])
    where = centers[:, axis, 3]
    if len(where) < 3 or np.any(np.diff(where) <= 0) or len({p["kind"] for p in parts}) != 1:
        return entity, None
    ar, ids, targets, normals = [], [], [], []
    for index, rows in frames.items():
        for row in rows:
            if row["id"] not in names:
                continue
            points = np.asarray(row["polygon"])
            a, b = points[:2].mean(0), points[2:].mean(0)
            direction = b - a
            if np.linalg.norm(direction) < .025 or np.any(abs(a-b) > .98):
                continue
            ar.append(int(index))
            ids.append(names.index(row["id"]))
            targets.append((a+b)/2)
            normals.append([-direction[1], direction[0]] / np.linalg.norm(direction))
    if len(set(ar)) < 5 or len(set(ids)) < len(names)*.65:
        return entity, None
    ar, ids, targets, normals = map(np.asarray, (ar, ids, targets, normals))
    test = np.isin(ar, np.unique(ar)[2::4])
    if len(set(ids[test])) < 2:
        return entity, None
    h, w = arrays["depth"].shape[1:]
    root = np.asarray(entity["entity_to_world"][0])
    mat = np.linalg.inv(arrays["c2w"][ar]) @ root
    K = arrays["K"][ar]
    spacing = np.median(np.diff(where))
    # Per-member bounded corrections retain the row's static geometry and depth.
    # A global offset and spacing correction absorb a biased row envelope.
    coords = (where-where.mean())/spacing
    base = centers[ids, :3, 3]
    def decode(value):
        return where + spacing*(value[0] + coords*value[1] + value[2:])
    def discrepancy(value):
        local = base.copy()
        local[:, axis] = decode(value)[ids]
        xyz = np.einsum("nij,nj->ni", mat[:, :3, :3], local) + mat[:, :3, 3]
        uvw = np.einsum("nij,nj->ni", K, xyz)
        uv = (uvw[:, :2]/uvw[:, 2:].clip(1e-5) + .5)/[w,h]
        return ((uv-targets)*normals).sum(1)
    def objective(value):
        offset = decode(value)
        return np.r_[discrepancy(value)[~test],
                     .025*np.maximum(.25-np.diff(offset)/spacing, 0.),
                     .001*value[2:]]
    initial = np.zeros(len(parts)+2)
    result = least_squares(objective, initial, bounds=([-2,-.35]+[-1.]*len(parts), [2,.35]+[1.]*len(parts)),
                           loss="soft_l1", f_scale=.012, max_nfev=50)
    before = float(np.median(abs(discrepancy(initial)[test])))
    after = float(np.median(abs(discrepancy(result.x)[test])))
    updated = decode(result.x)
    applied = after + .002 < before and bool(np.all(np.diff(updated) >= .18*spacing))
    info = dict(entity=entity["id"], held_out_frames=np.unique(ar[test]).tolist(),
                before=before, after=after, applied=applied)
    if not applied:
        return entity, info
    corrected = deepcopy(entity)
    for p, offset in zip(corrected["parts"], updated):
        p["canonical_to_entity"][axis][3] = float(offset)
    return corrected, info


def refine_endpoints(entity, arrays, frames, mapping):
    """Fit upright height and vertical center when the actual ends were seen."""
    names = {p["id"]: i for i, p in enumerate(entity["parts"])}
    samples = {}
    for t, rows in frames.items():
        for row in rows:
            witness = row.get("observed_ends")
            target = mapping.get(row["id"])
            if witness and target in names:
                samples.setdefault(target, {})[int(t)] = [witness["top"], witness["bottom"]]
    result, reports = deepcopy(entity), []
    root = np.asarray(entity["entity_to_world"][0])
    up = root[:3, 1]
    h, w = arrays["depth"].shape[1:]
    for name, views in samples.items():
        if len(views) < 3:
            continue
        frames = sorted(views)
        projection = arrays["K"][frames] @ (np.linalg.inv(arrays["c2w"][frames]) @ root)[:, :3]
        marks = np.array([views[t] for t in frames])
        part = result["parts"][names[name]]
        local = np.asarray(part["canonical_to_entity"])
        direction = local[:3, 1]
        if abs(direction[1]) < .99*np.linalg.norm(direction) or not np.isclose(np.linalg.norm(up), 1):
            continue
        tests = np.arange(len(frames)) % 3 == 1
        def residual(value):
            points = np.repeat(local[:3, 3][None], 2, axis=0)
            points[:, 1] += value[0]*abs(direction[1])
            points += np.array([.5, -.5])[:, None] * abs(direction)[None] * np.exp(value[1])
            uvw = np.einsum("fij,pj->fpi", projection, np.c_[points, np.ones(2)])
            return (uvw[..., :2]/uvw[..., 2:].clip(1e-6)+.5)/[w, h] - marks
        initial = np.zeros(2)
        solved = least_squares(lambda x: np.r_[residual(x)[~tests].ravel(), .003*x], initial,
                               bounds=([-1., -1.1], [1., 1.1]), loss="soft_l1", f_scale=.015, max_nfev=35)
        before = float(np.median(np.linalg.norm(residual(initial)[tests], axis=-1)))
        after = float(np.median(np.linalg.norm(residual(solved.x)[tests], axis=-1)))
        applied = after + .003 < before
        if applied:
            local[1, 3] += solved.x[0]*abs(direction[1])
            local[:3, 1] *= np.exp(solved.x[1])
            part["canonical_to_entity"] = local.tolist()
        reports.append(dict(member=name, held_out_frames=[t for t, test in zip(frames, tests) if test],
                            before=before, after=after, applied=applied))
    return result, reports


def changed_bindings(before, after):
    """An overlapping rival is a contradiction. Weak-strip abstention is not."""
    return {source: fitted for source, fitted in before.items() if source in after and after[source] != fitted}


def corroborated_member_marks(inventory, guided, shape):
    """Keep local features when they agree with the independently found shaft."""
    height, width = shape
    scale = np.array([width, height])
    local = {(row["member"], row["frame"]): row for row in guided}
    combined = []
    for row in inventory:
        extra = local.get((row["member"], row["frame"]))
        if extra is None:
            combined.append(row)
            continue
        first, second = (np.asarray(mark["axis"])*scale for mark in (row, extra))
        lo = max(first[0, 1], second[0, 1])
        hi = min(first[1, 1], second[1, 1])
        if hi-lo < max(4., .025*height):
            combined.append(row)
            continue
        sample = np.array([lo, hi])
        first_x = np.interp(sample, first[:, 1], first[:, 0])
        second_x = np.interp(sample, second[:, 1], second[:, 0])
        tolerance = max(3., .006*width)
        if np.max(abs(first_x-second_x)) > tolerance:
            combined.append(row)
            continue
        marks = {}
        direction = first[1]-first[0]
        normal = np.array([-direction[1], direction[0]])/np.linalg.norm(direction)
        for key in ("top", "bottom", "landmark"):
            if key not in row and key in extra:
                point = extra[key]["point"] if key == "landmark" else extra[key]
                if abs((np.asarray(point)*scale-first[0])@normal) <= tolerance:
                    marks[key] = extra[key]
        combined.append(dict(row, **marks))
    return combined


def refine_scene(path, scene, arrays, tracks, out, member_specs=()):
    updated = dict(scene, entities=[])
    reports = []
    specs = {spec["entity"]: spec for spec in member_specs}
    filtered = {}
    checked_specs = {}
    for entity in scene["entities"]:
        if entity["id"] in tracks and entity["motion"] == "static":
            eid = entity["id"]
            filtered[eid] = consistent_strips(entity, arrays, tracks[eid])
            if eid in specs:
                # A pose with physical observations is fit jointly below.
                # Do not first move its parts toward generated strips.
                updated["entities"].append(entity)
                continue
            entity, report = refine_members(entity, arrays, filtered[eid])
            if report:
                reports.append(report)
        updated["entities"].append(entity)
    ends = {}
    endpoint_tracks = {eid: frames for eid, frames in filtered.items() if eid not in specs}
    if any(row.get("observed_ends") for frames in endpoint_tracks.values() for rows in frames.values() for row in rows):
        from tools.scene_data.bind_scene_parts import bind_members
        mapping, _ = bind_members(updated, arrays, endpoint_tracks)
        for i, entity in enumerate(updated["entities"]):
            eid = entity["id"]
            if eid in mapping:
                updated["entities"][i], ends[eid] = refine_endpoints(entity, arrays, endpoint_tracks[eid], mapping[eid])
    evidence_reports = {}
    if member_specs:
        from scene_baseline.member_geometry import refine as fit_member_geometry
        from tools.scene_data.bind_scene_parts import bind_members

        for i, entity in enumerate(updated["entities"]):
            eid = entity["id"]
            if eid not in tracks or eid not in specs or entity["motion"] != "static":
                continue
            scope = {eid: filtered[eid]}
            baseline, _ = bind_members(dict(entities=[entity]), arrays, scope)
            bound = baseline[eid].copy()
            spec = specs[eid]
            # The source spec created the same part IDs as the initial assembly.
            # Keep that correspondence provisionally for unbound slots while
            # excluding collisions with an existing one-to-one association.
            occupied = set(bound.values())
            for part in entity["parts"]:
                name = part["id"]
                if name not in bound and name not in occupied:
                    bound[name] = name
            def remap(rows):
                return [dict(row, member=bound[row["member"]]) for row in rows if row["member"] in bound]
            guided = spec.get("member_evidence", [])
            independent, inventory_report = match_inventory(entity, arrays, spec.get("member_inventory", []))
            witnessed = {row["member"] for row in independent}
            local = remap(guided)
            independent = corroborated_member_marks(independent, local, arrays["depth"].shape[1:])
            evidence = [*independent, *consistent_axes(
                entity, arrays, [row for row in local if row["member"] not in witnessed])]
            retained = consistent_axes(entity, arrays, remap(spec.get("retained_member_evidence", [])))
            source_ids = {target: source for source, target in bound.items()}
            checked_specs[eid] = dict(spec, member_evidence=[
                dict(row, member=source_ids.get(row["member"], row["member"])) for row in evidence])
            if not evidence:
                evidence_reports[eid] = dict(applied=False, reason="new_evidence_for_unbound_members",
                                             inventory=inventory_report)
                continue
            candidate, diagnostic = fit_member_geometry(
                entity, arrays, evidence, retained)
            evidence_reports[eid] = diagnostic
            diagnostic["inventory"] = inventory_report
            diagnostic["independent_axis_count"] = len(independent)
            diagnostic["rejected_evidence_count"] = len(guided) - (len(evidence) - len(independent))
            if not diagnostic["applied"]:
                continue
            rebound, _ = bind_members(dict(entities=[candidate]), arrays, scope)
            changes = changed_bindings(baseline[eid], rebound[eid])
            # A held-out physical observation takes precedence over a generated strip.
            superseded = {source: part for source, part in changes.items()
                          if part in witnessed and part in diagnostic["after_px"]}
            if superseded:
                diagnostic["superseded_strip_bindings"] = superseded
                changes = {source: part for source, part in changes.items() if source not in superseded}
            if changes:
                diagnostic.update(applied=False, reason="source_member_bindings_regressed",
                                  affected_bindings=changes)
            else:
                updated["entities"][i] = candidate
                checked_specs[eid]["verified_inventory"] = [
                    row for row in independent if row["member"] in diagnostic["after_px"]]
                checked_specs[eid]["inventory_complete"] = (
                    len(witnessed) == len(entity["parts"])
                    and witnessed <= diagnostic["after_px"].keys()
                    and all(mark["status"] == "matched_by_complete_view_order"
                            for mark in inventory_report.values()))
    folder = new_run(out)
    write_json(folder/"report.json", dict(input_scene=reference(path), repeated_members=reports,
                                          physical_endpoints=ends, source_member_geometry=evidence_reports,
                                          retained_strip_counts={eid: sum(map(len, frames.values()))
                                                                 for eid, frames in filtered.items()}))
    if (any(row["applied"] for row in reports)
            or any(row["applied"] for rows in ends.values() for row in rows)
            or any(row["applied"] for row in evidence_reports.values())):
        write_json(folder/"scene.json", updated)
        return folder/"scene.json", updated, filtered, checked_specs
    return path, scene, filtered, checked_specs
