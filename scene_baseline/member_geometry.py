"""Fit repeated upright geometry using independently localized source members."""
from collections import Counter
from copy import deepcopy

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def validate_members(spec, frames):
    evidence = spec.get("member_evidence", [])
    if not isinstance(evidence, list):
        raise ValueError("Repeated member evidence must be a list")
    seen = set()
    names = {part["id"] for part in spec["parts"]}
    for row in evidence:
        frame, member = row["frame"], row["member"]
        if (member not in names or type(frame) is not int or not 0 <= frame < frames
                or (member, frame) in seen or not isinstance(row["evidence"], str)
                or not row["evidence"].strip()):
            raise ValueError("Member evidence must identify a unique visible member and frame")
        seen.add((member, frame))
        axis = np.asarray(row["axis"], float)
        if (axis.shape != (2, 2) or not np.isfinite(axis).all()
                or np.any((axis < 0) | (axis > 1)) or axis[1, 1] <= axis[0, 1]):
            raise ValueError("Member axis requires two visible points from top to bottom")
        points = [row[key] for key in ("top", "bottom") if key in row]
        if "landmark" in row:
            landmark = row["landmark"]
            if not isinstance(landmark["name"], str) or not landmark["name"].strip():
                raise ValueError("Shared landmark needs a semantic identity")
            points.append(landmark["point"])
        for point in points:
            uv = np.asarray(point, float)
            if uv.shape != (2,) or not np.isfinite(uv).all() or np.any((uv <= 0) | (uv >= 1)):
                raise ValueError("Physical member points must be visible inside the image")


def measure(residual, mask, members, names):
    """Summarize pixel errors with equal weight per observed member."""
    errors = np.sqrt(np.mean(residual**2, axis=1))
    return {name: float(np.median(errors[mask & (members == i)]))
            for i, name in enumerate(names) if np.any(mask & (members == i))}


def refine(entity, arrays, evidence):
    names = [part["id"] for part in entity["parts"]]
    members = np.array([names.index(row["member"]) for row in evidence])
    frames = np.array([row["frame"] for row in evidence])
    h, w = arrays["depth"].shape[1:]
    test = np.isin(frames, np.unique(frames)[1::3])
    summary = {name: dict(
        axis_frames=sorted({r["frame"] for r in evidence if r["member"] == name}),
        top_frames=sorted({r["frame"] for r in evidence if r["member"] == name and "top" in r}),
        bottom_frames=sorted({r["frame"] for r in evidence if r["member"] == name and "bottom" in r}),
        landmark_frames=sorted({r["frame"] for r in evidence if r["member"] == name and "landmark" in r}),
    ) for name in names}
    report = dict(applied=False, members=summary, held_out_frames=np.unique(frames[test]).tolist())
    if len(np.unique(frames[~test])) < 2 or len(np.unique(members[~test])) < 2 or len(np.unique(members[test])) < 2:
        return entity, dict(report, reason="insufficient_independent_views")
    # Unchecked identities only receive the shared transformation. Individual
    # offsets require their own train and held-out evidence.
    training = Counter(members[~test])
    checked_offsets = sorted({i for i in members[test] if training[i] >= 2})
    offsets_index = {i: j for j, i in enumerate(checked_offsets)}
    root = np.asarray(entity["entity_to_world"][0])
    parts = np.array([p["canonical_to_entity"] for p in entity["parts"]])
    span = np.ptp(parts[:, 0, 3])
    height = np.median(parts[:, 1, 1])
    if span <= 0 or height <= 0 or not np.allclose(parts[:, :3, 1] @ [1, 0, 1], 0, atol=1e-7):
        return entity, dict(report, reason="not_an_upright_row")
    spacing = span/max(1, len(parts)-1)
    frame_projection = arrays["K"][frames] @ np.linalg.inv(arrays["c2w"][frames])[:, :3]
    axes = np.asarray([row["axis"] for row in evidence]) * [w, h] - .5
    delta = axes[:, 1]-axes[:, 0]
    direction = delta/np.linalg.norm(delta, axis=1)[:, None]
    normal = direction[:, ::-1]*[-1, 1]
    fields = {}
    for field in ("top", "bottom"):
        mask = np.array([field in row for row in evidence])
        points = np.asarray([row.get(field, [0, 0]) for row in evidence])*[w, h]-.5
        fields[field] = mask, points
    landmark_members = {}
    for i, row in enumerate(evidence):
        if "landmark" in row and not test[i]:
            landmark_members.setdefault(row["landmark"]["name"], set()).add(int(members[i]))
    landmarks = [key for key, ids in sorted(landmark_members.items()) if len(ids) >= 2]
    landmark_ids = np.array([landmarks.index(row["landmark"]["name"])
                             if row.get("landmark", {}).get("name") in landmarks else -1 for row in evidence])
    targets = np.asarray([row.get("landmark", {}).get("point", [0, 0]) for row in evidence])*[w,h]-.5
    landmark_mask = landmark_ids >= 0
    x_offsets = 6+len(checked_offsets)
    def decode(value):
        rotation = root[:3, :3] @ Rotation.from_euler("y", value[3]).as_matrix()
        center = root[:3, 3] + value[:3] * height
        matrices = parts.copy()
        matrices[:, 0, 3] *= np.exp(value[4])
        for i, j in offsets_index.items():
            matrices[i, 0, 3] += value[6+j]*spacing
        matrices[:, 1, :4] *= np.exp(value[5])
        return rotation, center, matrices
    def projection(rot, center, matrices, station):
        point = matrices[members, :3, 3] + matrices[members, :3, 1]*station[:, None]
        world = point @ rot.T + center
        pixels = np.einsum("nij,nj->ni", frame_projection, np.c_[world, np.ones(len(world))])
        return pixels[:, :2]/pixels[:, 2:].clip(1e-6), pixels[:, 2]
    def discrepancy(value):
        rot, center, matrices = decode(value)
        top, z_top = projection(rot, center, matrices, np.full(len(frames), .5))
        bottom, z_base = projection(rot, center, matrices, np.full(len(frames), -.5))
        lateral = [(normal*(end-axes[:, 0])).sum(1) for end in (top, bottom)]
        coverage = [np.maximum(((top-axes[:, 0])*direction).sum(1), 0),
                    np.maximum(((axes[:, 1]-bottom)*direction).sum(1), 0)]
        marks = [((point-fields[key][1])*fields[key][0][:, None]) for key, point in (("top", top), ("bottom", bottom))]
        if landmarks:
            station = value[x_offsets:][landmark_ids]
            found, _ = projection(rot, center, matrices, station)
            marks.append((found-targets)*landmark_mask[:, None])
        behind = np.maximum(.01*height-np.minimum(z_top, z_base), 0)/height*max(h,w)
        return np.column_stack([*lateral, *coverage, *marks, behind])
    initial = np.zeros(x_offsets+len(landmarks))
    # Shared priors preserve the single-view scale gauge and the original
    # row topology. They are separate from source evidence and its validation.
    prior = np.r_[[.008,.006,.016,.006,.006,.006],
                  np.full(len(checked_offsets), .008), np.full(len(landmarks), .003)]
    def objective(value):
        _, _, matrices = decode(value)
        spacing_error = np.maximum(.2-np.diff(matrices[:, 0, 3])/spacing, 0)
        return np.r_[discrepancy(value)[~test].ravel()/max(h,w), prior*value, .06*spacing_error]
    bounds = np.r_[[1.5, 1.5, 1.5, .9, .7, .7], np.full(len(checked_offsets), .65),
                   np.full(len(landmarks), .48)]
    result = least_squares(objective, initial, bounds=(-bounds, bounds), loss="soft_l1", f_scale=.008, max_nfev=90)
    # Score the same fitted landmark height in both geometries so the original
    # candidate is not penalized for having no landmark parameter.
    initial[x_offsets:] = result.x[x_offsets:]
    before = measure(discrepancy(initial), test, members, names)
    after = measure(discrepancy(result.x), test, members, names)
    report.update(before_px=before, after_px=after, shared_landmarks=landmarks)
    if not before or np.mean(list(after.values())) + .5 >= np.mean(list(before.values())):
        return entity, dict(report, reason="held_out_error_did_not_improve")
    if any(after[key] > value + max(1.5, value*.2) for key, value in before.items()):
        return entity, dict(report, reason="held_out_member_regressed")
    rotation, center, matrices = decode(result.x)
    if np.any(np.diff(matrices[:, 0, 3]) <= .18*spacing):
        return entity, dict(report, reason="member_order_conflict")
    replacement = deepcopy(entity)
    root = root.copy()
    root[:3, :3], root[:3, 3] = rotation, center
    replacement["entity_to_world"][0] = root.tolist()
    for part, matrix in zip(replacement["parts"], matrices):
        part["canonical_to_entity"] = matrix.tolist()
    report.update(applied=True, independently_adjusted_members=[names[i] for i in checked_offsets],
                  depth_status="relative_depth_estimated_with_shared_scale_prior")
    return replacement, report
