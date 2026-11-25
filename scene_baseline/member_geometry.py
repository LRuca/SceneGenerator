"""Fit repeated upright geometry using independently localized source members."""
from collections import Counter
from copy import deepcopy

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def validate_members(spec, frames, key="member_evidence"):
    evidence = spec.get(key, [])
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


def holdout_frames(frames, members):
    """Cover distinct members while preserving their training views."""
    unique = np.unique(frames)
    order = np.r_[unique[1::3], unique[::3], unique[2::3]].tolist()
    coverage = {t: set(members[frames == t]) for t in order}
    remaining = Counter(members)
    covered, held = set(), []
    minimum = {i: min(2, n-1) for i,n in remaining.items()}
    while len(held) < max(1, len(unique)//3):
        usable = [t for t in order if all(remaining[i] > max(1, minimum[i]) for i in coverage[t])]
        if not usable:
            break
        frame = max(usable, key=lambda t: len(coverage[t]-covered))
        held.append(frame)
        order.remove(frame)
        covered.update(coverage[frame])
        remaining.subtract(coverage[frame])
    return held


def consistent_axes(entity, arrays, rows):
    """Keep observations supported across views after subtracting camera motion."""
    if not rows:
        return []
    height, width = arrays["depth"].shape[1:]
    frames = np.array([row["frame"] for row in rows])
    parts = entity["parts"]
    ids = {part["id"]: i for i, part in enumerate(parts)}
    members = np.array([ids[row["member"]] for row in rows])
    root = np.asarray(entity["entity_to_world"][0])
    matrices = root @ np.asarray([part["canonical_to_entity"] for part in parts])
    ends = matrices[:, None, :3, 3] + np.array([.5, -.5])[None, :, None] * matrices[:, None, :3, 1]
    camera = arrays["K"][frames] @ np.linalg.inv(arrays["c2w"][frames])[:, :3]
    image = np.einsum("nij,pej->npei", camera, np.concatenate(
        (ends, np.ones((*ends.shape[:-1], 1))), axis=-1))
    projected = image[..., :2] / np.maximum(image[..., 2:], 1e-6)
    top, bottom = projected[:, :, 0], projected[:, :, 1]
    marks = np.array([row["axis"] for row in rows]).mean(1)*[width, height]-.5
    vertical = bottom[..., 1] - top[..., 1]
    at_mark = top[..., 0] + (marks[:, 1, None]-top[..., 1]) * np.divide(
        bottom[..., 0]-top[..., 0], vertical, out=np.zeros_like(vertical), where=abs(vertical) > 1.)
    index = np.arange(len(rows))
    expected = at_mark[index, members]
    offsets = marks[:, 0]-expected
    separation = abs(at_mark-expected[:, None])
    separation[index, members] = np.inf
    tolerance = np.clip(.24*separation.min(1), 3., .025*width)
    visible = (image[index, members, :, 2] > 0).all(1) & (vertical[index, members] > 1.)
    keep = np.zeros(len(rows), bool)
    for member in np.unique(members):
        selected = np.flatnonzero((members == member) & visible)
        if len(selected) < 2:
            continue
        distances = abs(offsets[selected, None]-offsets[selected])
        votes = distances <= np.minimum(tolerance[selected, None], tolerance[selected])
        support = votes.sum(1)
        # A second supported cluster indicates a slot change or an ambiguous
        # identity. Do not decide it by proximity to the current geometry.
        best = support.argmax()
        if support[best] < 2 or np.any((~votes[best]) & (support >= support[best])):
            continue
        keep[selected[votes[best]]] = True
    # Two assigned names must not explain the same image ridge. Prefer the
    # track supported by more views, then the label closer to its own seed.
    samples = []
    for member in np.unique(members[keep]):
        indices = np.flatnonzero(keep & (members == member))
        shift = np.median(offsets[indices])
        samples.append((indices, shift))
    claimed = []
    for indices, shift in sorted(samples, key=lambda item: (-len(item[0]), abs(item[1]))):
        for other, other_shift in claimed:
            i, j = members[indices[0]], members[other[0]]
            distance = abs(at_mark[indices, i]+shift - at_mark[indices, j]-other_shift)
            if np.median(distance) <= np.median(tolerance[indices]):
                keep[indices] = False
                break
        else:
            claimed.append((indices, shift))
    return [row for row, accepted in zip(rows, keep) if accepted]




def complete_row_mapping(rows, axes, projected, visible, names, width, height):
    """Use stable complete-view ordering when geometry is already displaced."""
    groups = {}
    for index, row in enumerate(rows):
        groups.setdefault(row["frame"], []).append(index)
    orders = []
    for indices in groups.values():
        if len(indices) != len(names) or not visible[indices[0]].all():
            continue
        source = axes[indices]
        model = projected[indices[0]]
        # Compare axes on a common scanline. Enforce distinct projected
        # members and reject crossing orders throughout the middle of the view.
        def scanline(lines, y):
            start, end = lines.transpose(1, 0, 2)
            return start[:, 0] + (y-start[:, 1]) * (end[:, 0]-start[:, 0]) / (end[:, 1]-start[:, 1])
        order = None
        for y in (.3*height, .5*height, .7*height):
            source_x, model_x = scanline(source, y), scanline(model, y)
            source_order, model_order = np.argsort(source_x), np.argsort(model_x)
            if (np.diff(source_x[source_order]).min(initial=np.inf) < max(3., .004*width)
                    or np.diff(model_x[model_order]).min(initial=np.inf) < 1.):
                order = None
                break
            mapping = {rows[indices[i]]["member"]: names[j] for i, j in zip(source_order, model_order)}
            if len(mapping) != len(names) or (order is not None and order != mapping):
                order = None
                break
            order = mapping
        if order is not None:
            orders.append(order)
    if len(orders) < 2 or any(order != orders[0] for order in orders[1:]):
        return {}
    # The group labels must also be compatible with the order in the
    # partially visible views, where an identity swap can otherwise hide.
    order = orders[0]
    partial_support = Counter()
    partial_frames = 0
    for indices in groups.values():
        source = axes[indices]
        if len(indices) < 2:
            continue
        y = .5*height
        start, end = source.transpose(1, 0, 2)
        xs = start[:, 0] + (y-start[:, 1])*(end[:, 0]-start[:, 0])/(end[:, 1]-start[:, 1])
        ranks = [names.index(order[rows[indices[i]]["member"]]) for i in np.argsort(xs)]
        if not (np.all(np.diff(ranks) > 0) or np.all(np.diff(ranks) < 0)):
            return {}
        if len(orders) == 2 and (len(names)+1)//2 <= len(indices) < len(names):
            # Incomplete views can confirm the assignment by the order of
            # the visible subset, independent of the current lateral offsets.
            expected = scanline(projected[indices[0]], y)[ranks]
            if np.any(np.diff(expected) < 1.) or not visible[indices[0], ranks].all():
                return {}
            partial_frames += 1
            partial_support.update(ranks)
    if len(orders) == 2 and (partial_frames < 2 or len(partial_support) != len(names)):
        return {}
    return order

def match_inventory(entity, arrays, rows):
    """Associate independently named tracks to distinct, projected members."""
    if not rows:
        return [], {}
    h, w = arrays["depth"].shape[1:]
    frames = np.array([row["frame"] for row in rows])
    names = [part["id"] for part in entity["parts"]]
    root = np.asarray(entity["entity_to_world"][0])
    parts = root @ np.asarray([part["canonical_to_entity"] for part in entity["parts"]])
    ends = parts[:, None, :3, 3] + np.array([.5, -.5])[None, :, None] * parts[:, None, :3, 1]
    camera = arrays["K"][frames] @ np.linalg.inv(arrays["c2w"][frames])[:, :3]
    points = np.einsum("nij,pej->npei", camera, np.concatenate(
        (ends, np.ones((*ends.shape[:-1], 1))), axis=-1))
    projected = points[..., :2] / np.maximum(points[..., 2:], 1e-6)
    start, end = projected[:, :, 0], projected[:, :, 1]
    delta = end - start
    axes = np.asarray([row["axis"] for row in rows]) * [w, h] - .5
    slope = np.divide(delta[:, :, 0], delta[:, :, 1], out=np.zeros_like(delta[:, :, 0]),
                      where=abs(delta[:, :, 1]) > 1.)
    at_y = start[:, :, None, 0] + slope[:, :, None] * (axes[:, None, :, 1] - start[:, :, None, 1])
    distances = abs(at_y - axes[:, None, :, 0]).mean(axis=-1)
    visible = (points[..., 2] > 0).all(axis=-1) & (delta[:, :, 1] > 1.)
    distances[~visible] = np.inf

    groups = {}
    for index, row in enumerate(rows):
        groups.setdefault(row["member"], []).append(index)
    if len(groups) == len(names):
        order = complete_row_mapping(rows, axes, projected, visible, names, w, h)
        if order:
            report = {source: dict(status="matched_by_complete_view_order", member=member,
                                  frames=[int(frames[i]) for i in groups[source]])
                      for source, member in order.items()}
            return [dict(row, member=order[row["member"]]) for row in rows], report

    report, provisional = {}, {}
    claimed = Counter()
    for source, indices in groups.items():
        residual = distances[indices]
        closest = np.argmin(residual, axis=1)
        best = int(closest[0])
        status = "assignment_ambiguous"
        if len(indices) >= 2 and np.all(closest == best):
            error = residual[:, best]
            runner_up = np.delete(residual, best, axis=1).min(axis=1, initial=np.inf)
            tolerance = np.minimum(.035*w, .75*runner_up)
            if np.all(error <= tolerance) and np.all(runner_up >= error + max(2., .003*w)):
                provisional[source] = best
                claimed[best] += 1
                status = "matched"
        report[source] = dict(status=status, frames=[int(frames[i]) for i in indices])

    accepted = []
    for source, part in provisional.items():
        if claimed[part] > 1:
            report[source]["status"] = "competing_visible_tracks"
            continue
        report[source]["member"] = names[part]
        accepted.extend(dict(rows[index], member=names[part]) for index in groups[source])
    return accepted, report


def refine(entity, arrays, evidence, retained=()):
    names = [part["id"] for part in entity["parts"]]

    evidence = [*evidence, *retained]
    new = np.arange(len(evidence)) < len(evidence)-len(retained)
    members = np.array([names.index(row["member"]) for row in evidence])
    frames = np.array([row["frame"] for row in evidence])
    h, w = arrays["depth"].shape[1:]
    held = holdout_frames(frames[new], members[new])
    test = new & np.isin(frames, held)
    train = ~np.isin(frames, held)
    summary = {name: dict(
        axis_frames=sorted({r["frame"] for r in evidence if r["member"] == name}),
        top_frames=sorted({r["frame"] for r in evidence if r["member"] == name and "top" in r}),
        bottom_frames=sorted({r["frame"] for r in evidence if r["member"] == name and "bottom" in r}),
        landmark_frames=sorted({r["frame"] for r in evidence if r["member"] == name and "landmark" in r}),
    ) for name in names}
    report = dict(applied=False, members=summary, held_out_frames=np.unique(frames[test]).tolist())
    if len(np.unique(frames[train & new])) < 2 or len(np.unique(members[train & new])) < 2 or len(np.unique(members[test])) < 2:
        return entity, dict(report, reason="insufficient_independent_views")
    # Unchecked identities only receive the shared transformation. Individual
    # offsets require their own train and held-out evidence.
    training = Counter(members[train & new])
    checked_offsets = sorted({i for i in members[test] if training[i] >= 2})
    offsets_index = {i: j for j, i in enumerate(checked_offsets)}
    root = np.asarray(entity["entity_to_world"][0])
    parts = np.array([p["canonical_to_entity"] for p in entity["parts"]])
    span = np.ptp(parts[:, 0, 3])
    height = np.median(parts[:, 1, 1])
    if span <= 0 or height <= 0 or not np.allclose(parts[:, [0,2], 1], 0, atol=1e-7):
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
        if "landmark" in row and train[i]:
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
    original_anchor_errors = np.sqrt(np.mean(discrepancy(initial)**2, axis=1))
    anchor_train = ~new & train
    anchor_limit = original_anchor_errors + np.maximum(1., .10*original_anchor_errors)
    def objective(value):
        _, _, matrices = decode(value)
        spacing_error = np.maximum(.2-np.diff(matrices[:, 0, 3])/spacing, 0)
        errors = discrepancy(value)
        anchor_error = np.sqrt(np.mean(errors[anchor_train]**2, axis=1))
        anchor_excess = np.maximum(anchor_error-anchor_limit[anchor_train], 0)
        return np.r_[errors[train & new].ravel()/max(h,w),
                     5.*anchor_excess/max(h,w), prior*value, .06*spacing_error]
    bounds = np.r_[[1.5, 1.5, 1.5, .9, .7, .7], np.full(len(checked_offsets), .65),
                   np.full(len(landmarks), .48)]
    result = least_squares(objective, initial, bounds=(-bounds, bounds), loss="soft_l1", f_scale=.008, max_nfev=90)
    # Score the same fitted landmark height in both geometries so the original
    # candidate is not penalized for having no landmark parameter.
    initial[x_offsets:] = result.x[x_offsets:]
    before = measure(discrepancy(initial), test, members, names)
    anchors_before = measure(discrepancy(initial), ~new, members, names)
    # Try smaller geometry steps under the same per-member checks.
    # The optimizer only sees training frames, while this gate checks held-out
    # members and the previously anchored ends before committing a change.
    def candidates():
        for fraction in (1., .875, .75, .5, .25, .125, 0.):
            scaled = result.x.copy()
            scaled[:x_offsets] *= fraction
            if fraction < 1. and checked_offsets:
                offset_slice = slice(6, x_offsets)

                def residual(offsets):
                    trial = scaled.copy()
                    trial[offset_slice] = offsets
                    return objective(trial)

                fitted = least_squares(residual, scaled[offset_slice],
                                       bounds=(-bounds[offset_slice], bounds[offset_slice]),
                                       loss="soft_l1", f_scale=.008, max_nfev=30)
                adjusted = scaled.copy()
                adjusted[offset_slice] = fitted.x
                yield fraction, "refitted_members", adjusted
            if fraction > 0.:
                yield fraction, "scaled_update", scaled

    failures = []
    accepted = False
    for fraction, mode, value in candidates():
        errors = discrepancy(value)
        anchors_after = measure(errors, ~new, members, names)
        after = measure(errors, test, members, names)
        rotation, center, matrices = decode(value)
        if any(anchors_after[key] > error + max(1.5, error*.15)
               for key, error in anchors_before.items()):
            reason = "prior_member_evidence_conflict"
        elif not before or np.mean(list(after.values())) + .5 >= np.mean(list(before.values())):
            reason = "held_out_error_did_not_improve"
        elif any(after[key] > error + max(1.5, error*.2) for key, error in before.items()):
            reason = "held_out_member_regressed"
        elif np.any(np.diff(matrices[:, 0, 3]) <= .18*spacing):
            reason = "member_order_conflict"
        else:
            accepted = True
            break
        failures.append(dict(fraction=fraction, mode=mode, reason=reason))
    report.update(retained_before_px=anchors_before, retained_after_px=anchors_after,
                  geometry_step_fraction=fraction, geometry_step_mode=mode, rejected_steps=failures,
                  before_px=before, after_px=after, shared_landmarks=landmarks)
    if not accepted:
        return entity, dict(report, reason=failures[0]["reason"])
    replacement = deepcopy(entity)
    root = root.copy()
    root[:3, :3], root[:3, 3] = rotation, center
    replacement["entity_to_world"][0] = root.tolist()
    for part, matrix in zip(replacement["parts"], matrices):
        part["canonical_to_entity"] = matrix.tolist()
    report.update(applied=True, independently_adjusted_members=[names[i] for i in checked_offsets],
                  depth_status="relative_depth_estimated_with_shared_scale_prior")
    return replacement, report
