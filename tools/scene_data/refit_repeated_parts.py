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


def refine_scene(path, scene, arrays, tracks, out):
    updated = dict(scene, entities=[])
    reports = []
    for entity in scene["entities"]:
        if entity["id"] in tracks and entity["motion"] == "static":
            entity, report = refine_members(entity, arrays, tracks[entity["id"]])
            if report:
                reports.append(report)
        updated["entities"].append(entity)
    folder = new_run(out)
    write_json(folder/"report.json", dict(input_scene=reference(path), repeated_members=reports))
    if any(row["applied"] for row in reports):
        write_json(folder/"scene.json", updated)
        return folder/"scene.json", updated
    return path, scene
