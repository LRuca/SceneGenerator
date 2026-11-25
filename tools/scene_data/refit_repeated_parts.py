"""Refine repeated static member locations against their source tracks."""
from copy import deepcopy

import numpy as np
from scipy.optimize import least_squares

from scene_baseline.storage import new_run, reference, write_json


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
    return {source: fitted for source, fitted in before.items() if after.get(source) != fitted}


def refine_scene(path, scene, arrays, tracks, out, member_specs=()):
    updated = dict(scene, entities=[])
    reports = []
    for entity in scene["entities"]:
        if entity["id"] in tracks and entity["motion"] == "static":
            entity, report = refine_members(entity, arrays, tracks[entity["id"]])
            if report:
                reports.append(report)
        updated["entities"].append(entity)
    ends = {}
    if any(row.get("observed_ends") for frames in tracks.values() for rows in frames.values() for row in rows):
        from tools.scene_data.bind_scene_parts import bind_members
        mapping, _ = bind_members(updated, arrays, tracks)
        for i, entity in enumerate(updated["entities"]):
            eid = entity["id"]
            if eid in mapping:
                updated["entities"][i], ends[eid] = refine_endpoints(entity, arrays, tracks[eid], mapping[eid])
    evidence_reports = {}
    if member_specs:
        from scene_baseline.member_geometry import refine as fit_member_geometry
        from tools.scene_data.bind_scene_parts import bind_members

        specs = {spec["entity"]: spec for spec in member_specs}
        for i, entity in enumerate(updated["entities"]):
            eid = entity["id"]
            if eid not in tracks or eid not in specs or entity["motion"] != "static":
                continue
            scope = {eid: tracks[eid]}
            baseline, _ = bind_members(dict(entities=[entity]), arrays, scope)
            bound = baseline[eid]
            if not bound:
                evidence_reports[eid] = dict(applied=False, reason="no_bound_source_members")
                continue
            def remap(rows):
                return [dict(row, member=bound[row["member"]]) for row in rows if row["member"] in bound]
            spec = specs[eid]
            evidence = remap(spec["member_evidence"])
            if not evidence:
                evidence_reports[eid] = dict(applied=False, reason="new_evidence_for_unbound_members")
                continue
            candidate, diagnostic = fit_member_geometry(
                entity, arrays, evidence, remap(spec.get("retained_member_evidence", [])))
            evidence_reports[eid] = diagnostic
            if not diagnostic["applied"]:
                continue
            rebound, _ = bind_members(dict(entities=[candidate]), arrays, scope)
            changes = changed_bindings(bound, rebound[eid])
            if changes:
                diagnostic.update(applied=False, reason="source_member_bindings_regressed",
                                  affected_bindings=changes)
            else:
                updated["entities"][i] = candidate
    folder = new_run(out)
    write_json(folder/"report.json", dict(input_scene=reference(path), repeated_members=reports,
                                          physical_endpoints=ends, source_member_geometry=evidence_reports))
    if (any(row["applied"] for row in reports)
            or any(row["applied"] for rows in ends.values() for row in rows)
            or any(row["applied"] for row in evidence_reports.values())):
        write_json(folder/"scene.json", updated)
        return folder/"scene.json", updated
    return path, scene
