"""Compile VLM image observations and SAM masks into the three agent hypotheses.

Inputs are the confirmed SAM candidate per entity (annotations.selections), the
VLM landmark/contact/support/extent observations, the scene plan and the frozen
model recipe. Nothing here looks at a modeled result: the documents are built
from source-frame evidence only and checked with the same validators the model
stage uses.
"""
import argparse
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from scene_baseline.contracts import load_bundle
from scene_baseline.storage import inside, new_run, read_json, reference, sha256, verify, write_json
from tools.scene_data.proxy_templates import HUMAN_LANDMARKS, TEMPLATES, contact_part, landmark_local, template_for

REVIEWER = "scene_data.compile_hypotheses from VLM observations"
KEY_STEP = 4
MAX_GAP = 2
PHASE_PAD = 3
MIN_AREA = 12
MIN_KEY_GAP = 3      # shorter key-free runs never need a key
MAX_KEY_GAP = 16     # long gaps lower the threshold for requesting more evidence
SHAPE_TOL = (.15, .12, .04, .04)  # silhouette log-aspect and principal-axis (rad) deviation from interpolation that needs a key
REFILL_PER_ENTITY = 4
SIDES = ("left", "top", "right", "bottom")


def edges_box(mask, h, w):
    ys, xs = np.nonzero(mask)
    return [xs.min() / w, ys.min() / h, (xs.max() + 1) / w, (ys.max() + 1) / h]


def center_uv(point, h, w):
    return [(point[0] + .5) / w, (point[1] + .5) / h]


def touches_border(mask, margin=2):
    return bool(mask[:margin].any() or mask[-margin:].any() or mask[:, :margin].any() or mask[:, -margin:].any())


def visibility(masks):
    """Observed frames and the declared-visible frames after closing short gaps."""
    seen = np.array([m.sum() >= MIN_AREA for m in masks])
    shown = seen.copy()
    idx = np.flatnonzero(seen)
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= MAX_GAP + 1:
            shown[a + 1:b] = True
    return seen, shown


def spans(shown):
    edges = np.flatnonzero(np.diff(np.r_[False, shown, False]))
    return [(int(s), int(e) - 1) for s, e in edges.reshape(-1, 2)]


def unseen_intervals(masks, seen, shown, entity):
    n, out = len(shown), []
    for start, end in spans(~shown):
        neighbors = [t for t in (start - 1, end + 1) if 0 <= t < n and seen[t]]
        offscreen = bool(neighbors) and all(touches_border(masks[t]) for t in neighbors)
        where = "before it enters" if start == 0 else "after it leaves" if end == n - 1 else "between sightings"
        out.append(dict(frames=[start, end], basis="offscreen" if offscreen else "unresolved_path",
                        evidence=f"No SAM mask of {entity} {where} (geometry frames {start}-{end}); "
                                 + ("adjacent masks touch the image border." if offscreen
                                    else "adjacent masks are inside the frame, so the hidden path is unresolved.")))
    return out


def key_frames(seen, shown, masks, extra=()):
    """Every KEY_STEP-th observed frame per visible span, preferring masks clear of the border."""
    keys = set()
    for start, end in spans(shown):
        observed = [t for t in range(start, end + 1) if seen[t]]
        for block in range(start, end + 1, KEY_STEP):
            options = [t for t in observed if block <= t < block + KEY_STEP]
            if options:
                inner = [t for t in options if not touches_border(masks[t])]
                keys.add((inner or options)[0])
        if observed:
            keys.update((observed[0], observed[-1]))
        keys.update(t for t in extra if start <= t <= end and seen[t])
    return sorted(int(t) for t in keys)


def anchor_point(mask, gray):
    core = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=2)
    if core.sum() >= 9 and gray is not None:
        corners = cv2.goodFeaturesToTrack(gray, maxCorners=1, qualityLevel=.01, minDistance=3, mask=core)
        if corners is not None:
            return [float(v) for v in corners[0, 0]]
    distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.unravel_index(int(distance.argmax()), distance.shape)
    return [float(x), float(y)]


def geometry_gray(rgb, bundle, frame, w, h):
    src = np.rint(np.clip(rgb[int(bundle["frame_indices"][frame])], 0, 1) * 255).astype(np.uint8)
    warped = cv2.warpPerspective(src, np.asarray(bundle["original_to_model"][frame], float), (w, h))
    return cv2.cvtColor(warped, cv2.COLOR_RGB2GRAY)


def near_signs(rows, n, category, masks=None):
    """+1 when the near flank is the object's local +z side.

    Every pair of sided landmarks on one frame whose template x differs votes with its
    image order (the smaller local x on the left means +1), weighted by pixel separation
    and template spacing. Frames without a vote take the nearest measured frame; with no
    vote at all a grounded template with a signed front axis uses the silhouette's
    travel direction (the front leads). Returns signs, measured votes and the source."""
    template = TEMPLATES[category]
    by_frame = defaultdict(list)
    for row in rows:
        if row["kind"] != "landmark" or "geometry_point" not in row:
            continue
        base, _, side = row["part_id"].rpartition("_")
        if base in template["sided_landmarks"] and side in ("near", "far"):
            by_frame[row["geometry_frame"]].append((template["sided_landmarks"][base][0], row["geometry_point"][0]))
    measured = {}
    for frame, points in by_frame.items():
        vote = 0.
        for i, (xa, ua) in enumerate(points):
            for xb, ub in points[i + 1:]:
                if abs(xa - xb) >= .2 and abs(ua - ub) > 2:
                    vote += np.sign((xb - xa) * (ub - ua)) * abs(ua - ub) * abs(xa - xb)
        if vote:
            measured[frame] = 1 if vote > 0 else -1
    source = "landmark_order"
    if not measured and masks is not None and template.get("grounded") and template.get("front_axis"):
        seen = [t for t in range(len(masks)) if masks[t].sum() >= MIN_AREA]
        if len(seen) >= 2:
            cx = [np.nonzero(masks[t])[1].mean() for t in (seen[0], seen[-1])]
            width = np.median([np.ptp(np.nonzero(masks[t])[1]) + 1 for t in seen])
            if abs(cx[1] - cx[0]) > .5 * width:
                # front on the left (moving left) with front at local -x is the +1 case
                front_sign = -1 if template["front_axis"] == "-x" else 1
                measured = {seen[0]: int(np.sign(cx[0] - cx[1]) * -front_sign)}
                source = "travel_direction"
    if not measured:
        return {}, measured, None
    frames = np.array(sorted(measured))
    signs = {t: measured[int(frames[np.abs(frames - t).argmin()])] for t in range(n)}
    return signs, measured, source


def inside_box(point, mask_box, h, w, pad=.1):
    x0, y0, x1, y1 = mask_box
    u, v = center_uv(point, h, w)
    dx, dy = (x1 - x0) * pad, (y1 - y0) * pad
    return x0 - dx <= u <= x1 + dx and y0 - dy <= v <= y1 + dy


def contact_sides(mask, other, kernel):
    """Box sides of `mask` along which it adjoins `other`."""
    touch = cv2.dilate(mask.astype(np.uint8), kernel).astype(bool) & other
    if not touch.any():
        return []
    ys, xs = np.nonzero(mask)
    ty, tx = np.nonzero(touch)
    box, size = (xs.min(), ys.min(), xs.max(), ys.max()), (np.ptp(xs) + 1, np.ptp(ys) + 1)
    near = lambda values, edge, extent: np.mean(np.abs(values - edge) <= max(3, .08 * extent)) > .2
    return [side for side, values, edge, extent in zip(SIDES, (tx, ty, tx, ty), box, size + size)
            if near(values, edge, extent)]


def complete_frames(entity, masks, others, seen, shown, extents):
    """Frames whose mask is the whole silhouette up to listed truncated box sides.

    A mask cut only by the image border (sides found by the fitter) or along a box side
    that adjoins another modeled entity stays complete with that side open. A VLM extent
    for a hidden part, a sudden area drop or a contact not along a box side leaves the
    frame incomplete (the proxy then only has to contain the visible mask)."""
    area = masks.sum(axis=(1, 2)).astype(float)
    kernel = np.ones((5, 5), np.uint8)
    out, reasons, truncated = [], {}, []
    for t in np.flatnonzero(seen & shown):
        nearby = area[max(0, t - 4):t + 5]
        nearby = nearby[nearby > 0]
        reason, sides = None, []
        if t in extents:
            reason = "VLM extent marks a hidden part"
        elif area[t] < .8 * np.median(nearby) and not touches_border(masks[t]):
            reason = "area drops below its neighbours"
        else:
            for name, other in sorted(others.items()):
                found = contact_sides(masks[t], other[t], kernel)
                if (cv2.dilate(masks[t].astype(np.uint8), kernel).astype(bool) & other[t]).any() and not found:
                    reason = f"touches {name} away from a box side"
                    break
                sides += [(side, name) for side in found]
        if reason:
            reasons[int(t)] = reason
            continue
        out.append(int(t))
        for side, name in sides:
            truncated.append(dict(frame=int(t), side=side,
                                  evidence=f"{entity} mask adjoins {name} along its {side} box side on geometry frame {t}."))
    return out, reasons, truncated


def shape_features(mask):
    """Aspect, axis angle and image motion of a visible silhouette."""
    ys, xs = np.nonzero(mask)
    if len(xs) < MIN_AREA:
        return None
    aspect = np.log((np.ptp(xs) + 1) / (np.ptp(ys) + 1))
    cov = np.cov(np.c_[xs, ys].T)
    angle = .5 * np.arctan2(2 * cov[0, 1], cov[0, 0] - cov[1, 1])
    h, w = mask.shape
    return np.array([aspect, angle, xs.mean() / w, ys.mean() / h])


def gap_profile(keys, shown, features):
    """Key-free runs of visible frames with each frame's normalised silhouette deviation from
    interpolation between the bounding keys (or from the single bounding key at a span end)."""
    gaps = []
    for start, end in spans(shown):
        inside_keys = sorted(t for t in set(keys) if start <= t <= end)
        marks = [start - 1] + inside_keys + [end + 1]
        for a, b in zip(marks[:-1], marks[1:]):
            if b - a - 1 <= 0:
                continue
            fa = features.get(a) if a >= start else None
            fb = features.get(b) if b <= end else None
            deviation = {}
            for t in range(a + 1, b):
                f = features.get(t)
                if f is None or (fa is None and fb is None):
                    continue
                if fa is not None and fb is not None:
                    fraction = (t - a) / (b - a)
                    predicted = fa + (fb - fa) * fraction
                    predicted[1] = fa[1] + ((fb[1] - fa[1] + np.pi / 2) % np.pi - np.pi / 2) * fraction
                else:
                    predicted = fa if fa is not None else fb
                delta = np.abs(f - predicted)
                delta[1] = abs((f[1] - predicted[1] + np.pi / 2) % np.pi - np.pi / 2)
                deviation[t] = float(np.max(delta / SHAPE_TOL[:len(delta)]))
            # A visible span without any key has no pose at all: it always needs one.
            unkeyed = not inside_keys
            gaps.append(dict(bounds=(a + 1, b - 1), length=b - a - 1, deviation=deviation, unkeyed=unkeyed,
                             peak=float("inf") if unkeyed else max(deviation.values(), default=0.)))
    return gaps


def needs_key(gap):
    threshold = min(1., MAX_KEY_GAP / max(1, gap["length"]))
    return gap["unkeyed"] or (gap["length"] > MIN_KEY_GAP and gap["peak"] > threshold)


def largest_gap(frames, shown):
    """Longest run of visible frames without a key, with the key-free run bounds."""
    best = (0, None)
    for start, end in spans(shown):
        inside_keys = sorted(t for t in set(frames) if start <= t <= end)
        marks = [start - 1] + inside_keys + [end + 1]
        if not inside_keys:
            marks = [start - 1, end + 1]
        for a, b in zip(marks[:-1], marks[1:]):
            if b - a - 1 > best[0]:
                best = (b - a - 1, (a + 1, b - 1))
    return best


def rigid_pose(entity, category, rows, masks, seen, shown, h, w, report, complete=None, truncated=(), spec=None):
    template = template_for(category, spec)
    signs, measured, sign_source = (near_signs(rows, len(shown), category, masks) if template["sided_landmarks"]
                                    else ({}, {}, None))
    report["near_sign_measured"] = {str(k): v for k, v in sorted(measured.items())}
    report["near_sign_source"] = sign_source
    weights = template.get("landmark_weight", {})
    pads = template.get("mask_pad", {})
    points, dropped = defaultdict(dict), []
    for row in rows:
        if row["kind"] != "landmark" or "geometry_point" not in row:
            continue
        t = row["geometry_frame"]
        local = landmark_local(category, row["part_id"], signs.get(t), spec)
        reason = None
        if local is None:
            reason = "not a template landmark or side unresolved"
        elif not seen[t] or not shown[t]:
            reason = "frame without a visible mask"
        elif not inside_box(row["geometry_point"], edges_box(masks[t], h, w), h, w,
                            pads.get(row["part_id"].removesuffix("_near").removesuffix("_far"), .1)):
            reason = "point outside the confirmed mask box"
        uv = center_uv(row["geometry_point"], h, w)
        if reason is None and not all(0 <= c <= 1 for c in uv):
            reason = "outside the image"
        if reason is None and tuple(local) in points[t]:
            reason = "duplicate local point"
        if reason:
            dropped.append(dict(frame=t, part_id=row["part_id"], reason=reason))
            continue
        base = row["part_id"].removesuffix("_near").removesuffix("_far")
        points[t][tuple(local)] = dict(local=local, uv=uv, part=row["part_id"], weight=weights.get(base, 1.))

    def rank(t):
        local = np.array([p["local"] for p in points[t].values()], float)
        return int(np.linalg.matrix_rank(local - local.mean(0))) if len(local) > 1 else 0

    def entry(t, sparse=False):
        chosen = list(points[t].values())
        item = dict(frame=int(t), points=[dict(local=p["local"], uv=p["uv"], **({"weight": p["weight"]}
                                                                               if p["weight"] < 1 else {}))
                                          for p in chosen],
                    evidence="VLM landmarks " + ", ".join(p["part"] for p in chosen)
                             + f" on geometry frame {t} inside the confirmed {entity} mask.")
        if sparse:
            item["sparse"] = True
        return item

    # Graded evidence: four noncollinear rigid points make a key. A key-free run needs a
    # key when it is long or when the silhouette's aspect or principal axis departs from
    # interpolation between its bounding keys (adaptive to the motion). Such a run takes
    # the three-point frame with the largest departure; every other annotated frame
    # still constrains translation as an anchor.
    rigid_count = lambda t: sum(p["weight"] >= 1 for p in points[t].values())
    strong = sorted(t for t in points if len(points[t]) >= 4 and rigid_count(t) >= 3 and rank(t) >= 2)
    triples = sorted(t for t in points if t not in strong and len(points[t]) >= 3 and rank(t) >= 2)
    features = {t: f for t in range(len(shown)) if seen[t] for f in [shape_features(masks[t])] if f is not None}
    event_frames = {row["geometry_frame"] for row in rows if row.get("tool_priority")}
    promoted = [t for t in triples if t in event_frames]
    while True:
        open_gaps = [g for g in gap_profile(strong + promoted, shown, features)
                     if needs_key(g) or g["length"] > MAX_KEY_GAP]
        options = [(g["deviation"].get(t, 0.), t) for g in open_gaps for t in triples
                   if g["bounds"][0] <= t <= g["bounds"][1] and t not in promoted]
        if not options:
            break
        promoted.append(max(options)[1])
    key_frames_ = sorted(strong + promoted)
    keys = [entry(t, sparse=t in promoted) for t in key_frames_]
    anchors = [entry(t) for t in sorted(points) if t not in key_frames_ and points[t]]
    for t in sorted(points):
        if t not in key_frames_:
            dropped.append(dict(frame=int(t), part_id="*",
                                reason=f"only {len(points[t])} usable or collinear points; kept as translation anchor"))
    gap, bounds = largest_gap(key_frames_, shown)
    pending = [dict(frames=list(g["bounds"]), length=g["length"], unkeyed=g["unkeyed"],
                    peak_deviation=None if g["unkeyed"] else round(g["peak"], 2),
                    deviation={str(t): round(v, 2) for t, v in g["deviation"].items()})
               for g in gap_profile(key_frames_, shown, features) if needs_key(g)]
    report.update(rigid_keys=key_frames_, sparse_keys=sorted(promoted), anchor_frames=[a["frame"] for a in anchors],
                  dropped_landmarks=dropped, max_key_gap=int(gap),
                  max_key_gap_frames=list(bounds) if bounds else None, gaps_needing_keys=pending)
    if not keys:
        return None, signs
    pose = dict(front_axis=template["front_axis"], size_ratio=list(template["size_ratio"]),
                size_evidence=template["size_evidence"], keys=keys,
                parts=[dict(id=p["id"], center=list(p["center"]), size=list(p["size"])) for p in template["parts"]])
    if anchors:
        pose["anchors"] = anchors
    if template["grounded"]:
        pose["upright"] = True
    if complete:
        pose.update(occupancy="per_frame", complete_frames=complete,
                    complete_evidence="Compiler: mask clear of the image border and of other modeled entities, "
                                      "no VLM hidden-extent box and no area drop against neighbouring frames.")
    if truncated:
        pose["truncated_sides"] = list(truncated)
    return pose, signs


HUMAN_RATIO = dict(waist=.54, knee=.79)  # hip and knee heights between head top and ankle (manual default)
HUMAN_ANGLES = [.06, -.06]
HUMAN_KEY_GAP = 8


def mark_human_occlusions(item, frames, h, w):
    """Mask-derived points behind an observed foreground patch have zero image weight."""
    for key in item["keyframes"]:
        row = frames[key["frame"]]
        if not key["inferred"]:
            continue
        inferred = set(key["inferred"])
        hidden = set()
        if "bottom" in row["possible_crop_sides"]:
            hidden.update(inferred & {"knee", "ankle"})
        if "top" in row["possible_crop_sides"]:
            hidden.update(inferred & {"head"})
        for relation in row["occluders"]:
            if "polygon" not in relation:
                continue
            polygon = np.asarray(relation["polygon"], np.float32)
            for name in inferred:
                x, y = key["landmarks"][name]
                # Allow one local boundary bandwidth for quantization of the
                # abutting visible silhouette and occluder patch.
                if cv2.pointPolygonTest(polygon, (x, y), True) >= -2 / min(h, w):
                    hidden.add(name)
        if hidden:
            key["unobserved"] = sorted(hidden | set(key.get("unobserved", ())))


def mask_extremes(mask, h, w):
    ys, xs = np.nonzero(mask)
    top, bottom = ys.min(), ys.max()
    head = [float(np.median(xs[ys <= top + 2])), float(top)]
    foot = [float(np.median(xs[ys >= bottom - 2])), float(bottom)]
    return np.array(center_uv(head, h, w)), np.array(center_uv(foot, h, w))


def human_spatial(entity, rows, masks, seen, shown, h, w, report):
    """two_hinge_human keys: VLM head/waist/knee/ankle points, missing ones from the mask column."""
    marked, facing, dropped = defaultdict(dict), defaultdict(list), []
    amodal = {}
    for row in rows:
        t = row["geometry_frame"]
        if (row["kind"] != "extent" or row.get("visibility") != "partial"
                or not seen[t] or not shown[t] or "geometry_box_xyxy" not in row):
            continue
        x0, y0, x1, y1 = row["geometry_box_xyxy"]
        box = center_uv((x0, y0), h, w) + center_uv((x1, y1), h, w)
        visible = edges_box(masks[t], h, w)
        if (all(np.isfinite(box)) and box[0] < visible[2] and box[2] > visible[0]
                and abs(box[1]-visible[1]) < .15 and box[3] > visible[3] + .03):
            amodal[t] = box
    for row in rows:
        t = row["geometry_frame"]
        if not seen[t] or not shown[t] or "geometry_point" not in row:
            continue
        if row["kind"] == "facing" and "facing_deg" in row:
            facing[t].append(row["facing_deg"])
        elif row["kind"] == "landmark" and row["part_id"] in HUMAN_LANDMARKS:
            uv = center_uv(row["geometry_point"], h, w)
            if inside_box(row["geometry_point"], edges_box(masks[t], h, w), h, w, .1) and all(0 <= c <= 1 for c in uv):
                marked[t][row["part_id"]] = uv
            else:
                dropped.append(dict(frame=int(t), part_id=row["part_id"], reason="outside mask box or image"))
    frames = {t for t in marked if marked[t]} | set(amodal)
    # Every visible span gets keys at most HUMAN_KEY_GAP apart; mask-only keys are fully inferred.
    for start, end in spans(shown):
        inside = sorted(t for t in frames if start <= t <= end)
        bounds = [start - 1] + inside + [end + 1]
        for a, b in zip(bounds[:-1], bounds[1:]):
            limit = HUMAN_KEY_GAP if a >= start and b <= end else HUMAN_KEY_GAP // 2
            t = a + limit
            while t < b - (1 if b <= end else 0):
                options = [u for u in range(max(start, t - 2), min(end, t + 2) + 1) if seen[u]]
                if options:
                    frames.add(max(options, key=lambda u: masks[u].sum()))
                t += limit
        if not any(start <= t <= end for t in frames):
            frames.add(max((t for t in range(start, end + 1) if seen[t]), key=lambda u: masks[u].sum()))
    keys = []
    for t in sorted(frames):
        given = {k: np.asarray(v) for k, v in marked[t].items()}
        head, foot = mask_extremes(masks[t], h, w)
        top = given.get("head", head)
        bottom = given.get("ankle", foot).copy()
        if t in amodal and "ankle" not in given:
            bottom[1] = amodal[t][3]
        points, inferred = {}, []
        for name in HUMAN_LANDMARKS:
            if name in given:
                points[name] = given[name]
            else:
                inferred.append(name)
                points[name] = (top if name == "head" else bottom if name == "ankle"
                                else top + HUMAN_RATIO[name] * (bottom - top))
        seen_names = [n for n in HUMAN_LANDMARKS if n in given]
        keys.append(dict(frame=int(t), landmarks={k: [round(float(c), 4) for c in v] for k, v in points.items()},
                         angles=list(HUMAN_ANGLES), inferred=inferred,
                         evidence=(f"VLM {', '.join(seen_names)} on geometry frame {t}" if seen_names else
                                   f"Confirmed {entity} mask on geometry frame {t}")
                                  + "; missing body points from the mask top, bottom and body proportions."))
        if t in amodal:
            key = keys[-1]
            key["amodal_box"] = amodal[t]
            key["unobserved"] = sorted(set(key["inferred"]) - {"head"})
            key["evidence"] += " Separate VLM partial-visibility whole-body extent provides a soft prior."
    item = dict(id=entity, kind="two_hinge_human", keyframes=keys)
    directions = [dict(frame=int(t), offset_deg=round(float(np.degrees(np.angle(np.mean(np.exp(1j*np.radians(v)))))), 1))
                  for t, v in sorted(facing.items())]
    if directions:
        item["facing"] = dict(keys=directions, review_with=[],
                              evidence=f"VLM body facing of {entity} on frames {[d['frame'] for d in directions]}.")
    report.update(human_keys=[k["frame"] for k in keys], human_marked=sorted(int(t) for t in marked),
                  facing_frames=[d["frame"] for d in directions], dropped_landmarks=dropped)
    return item


def background_structures(rows, plan, taken, h, w, occupied=None, image=None):
    """Walls from VLM overview regions; static objects as upright boxes from VLM corner points."""
    walls, shapes, report = [], [], {}
    for spec in plan.get("structures", []):
        name = spec["id"]
        if name in taken:
            report[name] = "identifier already used"
            continue
        own = rows.get(name, [])
        if spec["kind"] in ("wall", "surface"):
            regions, targeted = {}, set()
            for row in own:
                if row["kind"] != "region" or "geometry_polygon" not in row:
                    continue
                polygon = np.clip([center_uv(p, h, w) for p in row["geometry_polygon"]], 0, 1)
                area = abs(cv2.contourArea(polygon.astype(np.float32)))
                t = int(row["geometry_frame"])
                is_targeted = row.get("tool_region", False)
                if area <= 1e-4 or t in targeted and not is_targeted:
                    continue
                if is_targeted and t not in targeted or area > regions.get(t, (0, None))[0]:
                    regions[t] = (area, polygon.round(4).tolist())
                    if is_targeted:
                        targeted.add(t)
            if not regions:
                report[name] = "no wall region"
                continue
            plane = dict(id=name, role=spec["kind"], fit_boundary=False, material=spec["material"],
                         evidence=spec["evidence"] + f" (VLM {spec['kind']} regions)",
                         regions=[dict(frame=t, polygon=regions[t][1]) for t in sorted(regions)])
            if spec["kind"] == "surface":
                # A near terrain or ledge (manual near_berm): its visible outline also bounds it.
                plane["bounds"] = plane["regions"]
            walls.append(plane)
            report[name] = dict(kind=spec["kind"], frames=sorted(regions))
            continue
        corners = defaultdict(dict)
        for row in own:
            if row["kind"] != "corner" or "geometry_point" not in row:
                continue
            code = row["part_id"][7:]
            local = [.5 if c == "p" else -.5 for c in code]
            corners[int(row["geometry_frame"])][tuple(local)] = [round(float(c), 4)
                                                                  for c in center_uv(row["geometry_point"], h, w)]
        # A corner placed on the image border is where the object leaves the frame, not its
        # end: drop such cut points when enough true corners remain (the box extends past).
        edge = lambda v: any(abs(c) < BORDER_CUT or abs(c - 1) < BORDER_CUT for c in v)
        marked = {t: dict(p) for t, p in corners.items()}
        kept = {t: {k: v for k, v in p.items() if not edge(v)} for t, p in corners.items()}
        if sum(len(v) for v in kept.values()) >= 4 and any(len(v) >= 3 for v in kept.values()):
            dropped = sum(len(v) for v in corners.values()) - sum(len(v) for v in kept.values())
            corners = defaultdict(dict, {t: p for t, p in kept.items() if p})
        else:
            dropped = 0
        total = sum(len(v) for v in corners.values())
        if total < 4 or not any(len(v) >= 3 for v in corners.values()):
            report[name] = f"only {total} corners"
            continue
        keyframes = [dict(frame=t, evidence=f"VLM corners of {name} on overview frame {t}.",
                          corners=[dict(local=list(k), uv=v) for k, v in sorted(points.items())])
                     for t, points in sorted(corners.items()) if points]
        repeat = spec.get("repeat")
        best = max(corners, key=lambda t: len(corners[t]))
        inside = np.array([v for v in corners[best].values() if all(0 <= c <= 1 for c in v)]
                          or list(corners[best].values()))
        anchor = np.clip(inside.mean(0), .01, .99)
        if occupied is not None and len(inside) >= 3 and not repeat:
            # Depth is read at the anchor pixel: take the hull pixel nearest its centroid
            # that no entity covers, so a passing entity does not set the object's depth.
            free = polygon_mask(np.clip(cv2.convexHull(np.float32(inside)).reshape(-1, 2), 0, 1), h, w) & ~occupied[best]
            ys, xs = np.nonzero(free)
            if len(xs):
                target = anchor * [w, h] - .5
                k = int(np.argmin((xs - target[0]) ** 2 + (ys - target[1]) ** 2))
                anchor = np.clip((np.array([xs[k], ys[k]]) + .5) / [w, h], .01, .99)
        length, height, depth = spec["proportions"]
        if repeat:
            # A row of separate members (posts, poles, pillars) spaced along the long axis;
            # the gaps stay empty instead of one solid block.
            count, kind = repeat["count"], repeat["part"]
            # Members are thin against their spacing (manual slalom: 1.5% of the row each);
            # the planner's depth is the row's, not a member's, so it only caps the width.
            width = float(np.clip(min(depth / length, .15 / count), .005, .8 / count))
            centers = np.linspace(-.5 + width / 2, .5 - width / 2, count)
            parts = [dict(id=f"{kind}_{i}", kind=kind, center=[round(float(c), 4), 0, 0], size=[round(width, 4), 1, 1])
                     for i, c in enumerate(centers)]
        else:
            parts = [dict(id="body", kind="box", center=[0, 0, 0], size=[1, 1, 1])]
        shape = dict(entity=name, orientation="upright", evidence=spec["evidence"] + " (VLM box corners)",
                     parts=parts,
                     dimension_ratios=[dict(axes=[1, 0], ratio=height/length, evidence="Planner proportions."),
                                       dict(axes=[2, 0], ratio=depth/length, evidence="Planner proportions.")],
                     unsegmented_background=True, material=spec["material"], keyframes=keyframes,
                     depth_anchor=dict(frame=int(best), uv=[round(float(c), 4) for c in anchor]))
        # Image hulls of the corner points stand in for the missing mask in the depth-order test.
        # A repeated row is mostly gaps, so its hull is not its silhouette: no hull ordering.
        # Image strips are clipped to the frame anyway, so border points still bound them.
        if repeat:
            shape["depth_anchor"]["mode"] = "scale_only"
        if repeat and image is not None:
            # The planner's even spacing and the VLM row ends are rough: snap the members to the
            # thin ridges actually seen along the row, then share their median row fractions.
            snapped = snap_members(marked, parts, width, image, occupied)
            if snapped:
                for i, part in enumerate(parts):
                    part["center"][0] = round(float(np.median([u[i] for u in snapped.values()])) - .5, 4)
                report_snap = {t: np.round(u, 3).tolist() for t, u in snapped.items()}
            else:
                report_snap = {}
        else:
            snapped, report_snap = {}, {}
        shape["_strips"] = member_strips(marked, parts, width, snapped) if repeat else {}
        shape["_regions"] = {} if repeat else {
            t: np.clip(cv2.convexHull(np.float32(list(p.values()))).reshape(-1, 2), 0, 1)
            for t, p in corners.items() if len(p) >= 3}
        shapes.append(shape)
        report[name] = dict(kind="object", corner_frames=sorted(corners), corners=total, border_cut_corners=dropped)
        if repeat:
            report[name]["member_snap"] = report_snap
    return walls, shapes, report


BORDER_CUT = .015


def row_face(points):
    """Homography from (along-row, up) fractions of the row's front face to image uv, or None."""
    ends = {}
    for sx in (-.5, .5):
        for sy in (-.5, .5):
            found = [v for k, v in points.items() if k[0] == sx and k[1] == sy]
            if found:
                ends[(sx, sy)] = np.mean(found, axis=0)
    if not all((sx, sy) in ends or (sx, -sy) in ends for sx in (-.5, .5) for sy in (-.5, .5)):
        return None
    if not any((sx, .5) in ends and (sx, -.5) in ends for sx in (-.5, .5)):
        return None

    def end(sx, sy):
        if (sx, sy) in ends:
            return ends[(sx, sy)]
        # An unmarked end is outside the image: continue the member along the direction
        # seen at the row's other end until it has left the frame.
        other = next(o for o in (-.5, .5) if (o, .5) in ends and (o, -.5) in ends)
        step = ends[(other, sy)] - ends[(other, -sy)]
        start = ends[(sx, -sy)]
        for scale in np.linspace(.5, 6, 23):
            point = start + step * scale
            if not (0 <= point[0] <= 1 and 0 <= point[1] <= 1):
                return point
        return start + step * 6
    # The row's face is a planar rectangle: a homography maps (along-row, up) fractions
    # to the image, so perspective foreshortening of the spacing is kept.
    source = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    target = np.float32([end(-.5, .5), end(.5, .5), end(.5, -.5), end(-.5, -.5)])
    if abs(cv2.contourArea(target)) < 1e-5:
        return None
    return cv2.getPerspectiveTransform(source, target)


def snap_members(corners, parts, width, image, occupied=None, columns=600, rows=80):
    """Row fractions of the members per overview frame, moved onto the thin ridges of the image.

    The row face is rectified; each column scores how much it differs from both columns one
    member width away (a thin upright standing out from what is behind it), ignoring entity
    pixels and pixels off the image. A shift and scale of the even layout is searched first,
    then each member moves locally to its strongest ridge."""
    out = {}
    expected = np.array([p["center"][0] + .5 for p in parts])
    spacing = np.median(np.diff(expected)) if len(expected) > 1 else .5
    for t, points in corners.items():
        H = row_face(points)
        if H is None:
            continue
        frame = np.asarray(image(t), np.float32)
        h, w = frame.shape[:2]
        S = np.diag([w, h, 1.]) @ H @ np.diag([1. / columns, 1. / rows, 1.])
        flat = cv2.warpPerspective(frame, S, (columns, rows), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
        valid = np.ones((h, w), np.uint8)
        if occupied is not None:
            valid[occupied[t]] = 0
        valid = cv2.warpPerspective(valid, S, (columns, rows), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_NEAREST) > 0
        d = max(2, int(round(width * columns)))
        if 2 * d >= columns:
            continue
        mid = flat[:, d:-d]
        diff = np.minimum(np.abs(mid - flat[:, :-2 * d]).sum(-1), np.abs(mid - flat[:, 2 * d:]).sum(-1))
        ok = valid[:, d:-d] & valid[:, :-2 * d] & valid[:, 2 * d:]
        count = ok.sum(0)
        score = np.where(count >= rows * .2, (diff * ok).sum(0) / np.maximum(count, 1), 0.)
        score = np.pad(score, d)
        score = np.convolve(score, np.ones(d) / d, mode="same")
        if not score.any():
            continue
        lookup = lambda u: score[np.clip(np.round(u * columns).astype(int), 0, columns - 1)]
        best, fit = -1., None
        for scale in np.linspace(.85, 1.15, 13):
            for shift in np.linspace(-.6, .6, 49) * spacing:
                u = .5 + (expected - .5) * scale + shift
                value = lookup(u).sum()
                if value > best:
                    best, fit = value, u
        snapped = []
        for u in fit:
            window = np.arange(max(0, int((u - .25 * spacing) * columns)), min(columns, int((u + .25 * spacing) * columns) + 1))
            snapped.append((window[np.argmax(score[window])] + .5) / columns if len(window) else u)
        snapped = np.array(snapped)
        if np.all(np.diff(snapped) > 0) and lookup(snapped).mean() > SNAP_CONTRAST * np.median(score[score > 0]):
            out[t] = snapped
    return out


SNAP_CONTRAST = 1.2


def member_strips(corners, parts, width, positions=None):
    """Image strips of repeated members per overview: the members sit at row fractions (snapped
    per frame when available, else the parts' layout) of the row's front face."""
    strips = {}
    for t, points in corners.items():
        H = row_face(points)
        if H is None:
            continue
        fractions = positions.get(t) if positions else None
        if fractions is None:
            fractions = [part["center"][0] + .5 for part in parts]
        rows = []
        for part, c in zip(parts, fractions):
            half = width / 2
            quad = cv2.perspectiveTransform(np.float32([[[c - half, 0], [c + half, 0], [c + half, 1], [c - half, 1]]]),
                                            H)[0].astype(float)
            span = abs(quad[1, 0] - quad[0, 0])
            if span < MEMBER_MIN_WIDTH:  # keep a resolvable strip around thin members
                grow = (MEMBER_MIN_WIDTH - span) / 2
                quad[[0, 3], 0] -= grow
                quad[[1, 2], 0] += grow
            rows.append(dict(id=part["id"], polygon=np.clip(quad, 0, 1).round(4).tolist()))
        strips[t] = rows
    return strips


def interpolate_strips(frames):
    """Propagate each observed member within its annotated time interval."""
    result = dict(frames)
    tracks = defaultdict(list)
    for t, members in sorted(frames.items()):
        for member in members:
            tracks[member["id"]].append((t, np.asarray(member["polygon"])))
    for identifier, keys in tracks.items():
        for (start, first), (end, last) in zip(keys, keys[1:]):
            for t in range(start + 1, end):
                # Existing observations take precedence for this member.
                if any(m["id"] == identifier for m in result.get(t, ())):
                    continue
                alpha = (t - start) / (end - start)
                polygon = ((1 - alpha) * first + alpha * last).round(4).tolist()
                result[t] = [*result.get(t, ()), dict(id=identifier, polygon=polygon)]
    return result


MEMBER_MIN_WIDTH = .012


ORDER_BAND = 3        # px dilation that makes two silhouettes adjacent
ORDER_DEPTH = .03     # relative depth gap across the shared boundary
ORDER_MIN_PIXELS = 12
ORDER_REGIONS = 12    # evidence frames with an occluder polygon per phase


def polygon_of(mask, h, w):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    contour = cv2.approxPolyDP(contour, max(1., .004 * max(h, w)), True).reshape(-1, 2)
    if len(contour) < 3:
        return None
    return np.clip((contour + .5) / [w, h], 0, 1).round(4).tolist()


def polygon_mask(polygon, h, w):
    canvas = np.zeros((h, w), np.uint8)
    cv2.fillPoly(canvas, [np.int32(np.round(np.asarray(polygon) * [w, h] - .5))], 1)
    return canvas.astype(bool)


def boundary_order(front, back, depth, kernel):
    """True when front is nearer than back across their shared boundary, None when not adjacent."""
    band_f = front & cv2.dilate(back.astype(np.uint8), kernel).astype(bool)
    band_b = back & cv2.dilate(front.astype(np.uint8), kernel).astype(bool)
    if band_f.sum() < ORDER_MIN_PIXELS or band_b.sum() < ORDER_MIN_PIXELS:
        return None
    df, db = np.median(depth[band_f]), np.median(depth[band_b])
    if not (np.isfinite(df) and np.isfinite(db)) or max(df, db) <= 0:
        return None
    gap = (db - df) / max(df, db)
    return 1 if gap > ORDER_DEPTH else -1 if gap < -ORDER_DEPTH else 0


STRIP_HOLLOW, STRIP_FILLED, STRIP_ROWS = .35, .75, 3


def strip_fill(region, mask):
    """Mean fill of the mask inside a member strip on rows where the mask flanks the strip on both sides."""
    rows = np.flatnonzero(region.any(1) & mask.any(1))
    fills = []
    for y in rows:
        xs = np.flatnonzero(region[y])
        x0, x1 = xs[0], xs[-1]
        reach = max(3, x1 - x0 + 1)
        left = mask[y, max(0, x0 - reach):x0].any()
        right = mask[y, x1 + 1:x1 + 1 + reach].any()
        if left and right:
            fills.append(mask[y, x0:x1 + 1].mean())
    return float(np.mean(fills)) if len(fills) >= STRIP_ROWS else None


def cluster(frames, pad):
    groups = []
    for t in sorted(frames):
        if groups and t - groups[-1][-1] <= pad:
            groups[-1].append(t)
        else:
            groups.append([t])
    return groups


def depth_order(masks, depth, walls, shape_regions, h, w, n, strips=None):
    """Observed occlusion from silhouettes that touch with a depth step; entities in front of walls."""
    kernel = np.ones((2 * ORDER_BAND + 1, 2 * ORDER_BAND + 1), np.uint8)
    found = defaultdict(dict)  # (front, back) -> {frame: polygon of the front}
    member_found = defaultdict(dict)  # (front, back, front_part, back_part) -> frame polygons
    names = sorted(masks)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            for t in range(n):
                if masks[a][t].sum() < MIN_AREA or masks[b][t].sum() < MIN_AREA:
                    continue
                order = boundary_order(masks[a][t], masks[b][t], depth[t], kernel)
                if order:
                    front, back = (a, b) if order > 0 else (b, a)
                    contact = cv2.dilate(masks[back][t].astype(np.uint8), kernel).astype(bool)
                    polygon = polygon_of(masks[front][t] & contact, h, w)
                    if polygon:
                        found[(front, back)][t] = polygon
    for shape, regions in shape_regions.items():
        for t, hull in regions.items():
            region = polygon_mask(hull, h, w)
            for e in names:
                body = masks[e][t] & ~region
                if masks[e][t].sum() < MIN_AREA:
                    continue
                structure_pixels = region & ~masks[e][t]
                order = boundary_order(structure_pixels, body, depth[t], kernel)
                if not order:
                    continue
                # A projected assembly hull can enclose background and empty
                # space. Its overlap with a foreground mask alone has no order.
                front, back = (shape, e) if order > 0 else (e, shape)
                visible_front = structure_pixels if order > 0 else masks[e][t]
                adjacent = body if order > 0 else structure_pixels
                contact = cv2.dilate(adjacent.astype(np.uint8), kernel).astype(bool)
                polygon = polygon_of(visible_front & contact, h, w)
                if polygon:
                    found[(front, back)][t] = polygon
    for shape, frames in (strips or {}).items():
        # A row of thin members: order each member strip against each entity on its own,
        # in both directions (the entity passes in front of some members, behind others).
        for t, members in frames.items():
            for e in names:
                if masks[e][t].sum() < MIN_AREA:
                    continue
                for member in members:
                    region = polygon_mask(member["polygon"], h, w)
                    overlap = masks[e][t] & region
                    if region.sum() < ORDER_MIN_PIXELS:
                        continue
                    # Silhouette form decides first (VGGT depth cannot resolve thin members):
                    # mask on both sides of the strip but hollow inside -> the member is nearer;
                    # mask filled across the strip -> the entity is nearer. Depth is the fallback.
                    fill = strip_fill(region, masks[e][t])
                    if fill is None:
                        order = boundary_order(region & ~masks[e][t], masks[e][t] & ~region, depth[t], kernel)
                        if order == 1 and overlap.sum() < .3 * region.sum():
                            fill = 0.
                        elif order == -1:
                            fill = 1.
                    if fill is not None and fill < STRIP_HOLLOW:
                        member_found[(shape, e, member["id"], "")][t] = member["polygon"]
                    elif fill is not None and fill > STRIP_FILLED:
                        polygon = polygon_of(overlap, h, w)
                        if polygon:
                            member_found[(e, shape, "", member["id"])][t] = polygon
    for plane in walls:
        if plane["role"] != "surface":
            continue
        # A near terrain surface hides the lower part of an entity behind it (manual near_berm).
        for region in plane["regions"]:
            t = region["frame"]
            area = polygon_mask(region["polygon"], h, w)
            for e in names:
                if masks[e][t].sum() < MIN_AREA:
                    continue
                order = boundary_order(area & ~masks[e][t], masks[e][t] & ~area, depth[t], kernel)
                if order == 1:
                    found[(plane["id"], e)][t] = region["polygon"]
    # Rows of members and terrain are passed through or over: depth order without separation.
    porous = set(strips or {}) | {p["id"] for p in walls if p["role"] == "surface"}
    phases, report = [], {}
    records = {(front, back, "", ""): frames for (front, back), frames in found.items()}
    records.update(member_found)
    for (front, back, front_part, back_part), frames in sorted(records.items()):
        key = f"{front}>{back}"
        report[key] = sorted(set(report.get(key, ())) | set(frames))
        endpoints = {}
        if front_part:
            endpoints["subject_part"] = front_part
        if back_part:
            endpoints["object_part"] = back_part
        for group in cluster(frames, 1):
            start, end = group[0], group[-1]
            pick = group
            phases.append(dict(frames=[start, end], evidence=f"{front} hides part of {back} near frames {group}.",
                               relations=[dict(kind="occludes", basis="observed", subject=front, object=back,
                                               evidence_frames=pick,
                                               nonpenetrating=not ({front, back} & porous),
                                               source_regions=[dict(frame=t, polygon=frames[t]) for t in pick],
                                               evidence=f"Observed boundary or strip evidence puts {front} "
                                                        f"in front of {back} on frames {group}.", **endpoints)]))
    fronts, backdrops = [], []
    for wall in walls:
        if wall["role"] != "wall":
            continue
        regions = sorted(wall["regions"], key=lambda r: r["frame"])
        behind_any, wall_fronts = False, []
        for e in names:
            frames, behind = [], []
            for t in range(n):
                body = masks[e][t]
                if body.sum() < MIN_AREA:
                    continue
                # Nearest annotated wall outline in time stands in for frames without one.
                region = min(regions, key=lambda r: abs(r["frame"] - t))
                surface = polygon_mask(region["polygon"], h, w) & ~body
                if surface.sum() < ORDER_MIN_PIXELS:
                    continue
                near = cv2.dilate(body.astype(np.uint8), np.ones((31, 31), np.uint8)).astype(bool) & surface
                reference_depth = np.median(depth[t][near if near.sum() >= ORDER_MIN_PIXELS else surface])
                # The wall is only a backdrop unless the entity is measurably behind it.
                if np.median(depth[t][body]) <= (1 + ORDER_DEPTH) * reference_depth:
                    frames.append(t)
                elif near.sum() >= ORDER_MIN_PIXELS:
                    behind.append(t)
            behind_any |= len(behind) > len(frames)
            if frames:
                report[f"{e}>{wall['id']}"] = frames
                if behind:
                    report[f"{wall['id']}>{e}"] = behind
                for group in cluster(frames, 2 * PHASE_PAD):
                    pick = sorted({group[int(round(k))]
                                   for k in np.linspace(0, len(group) - 1, min(ORDER_REGIONS, len(group)))})
                    wall_fronts.append(((max(0, group[0] - PHASE_PAD), min(n - 1, group[-1] + PHASE_PAD)),
                                        dict(kind="in_front_of", basis="observed", subject=e, object=wall["id"],
                                             evidence_frames=pick,
                                             evidence=f"{e} is not behind the surrounding {wall['id']} surface "
                                                      f"in VGGT depth on frames {group}.")))
        if behind_any:
            fronts += wall_fronts
        else:
            # Never seen hiding an entity: a backdrop that only frames the stage, drawn as a
            # perspective reference and not a solid that could cover the action (manual rear_fence).
            backdrops.append(wall["id"])
    for (start, end), relation in fronts:
        phases.append(dict(frames=[start, end], relations=[relation],
                           evidence=f"{relation['subject']} seen against {relation['object']}."))
    report["backdrops"] = backdrops
    return phases, report


def opening_phases(plan, walls, masks, mapping, source_hw, model_hw):
    """Bind source-observed wall apertures to the existing passage contract."""
    wall_specs = {wall["id"]: wall for wall in walls if wall["role"] == "wall"}
    sh, sw = source_hw
    h, w = model_hw
    passage_ids, phases = set(), []
    for opening in plan.get("passages", []):
        wall = wall_specs.get(opening["wall"])
        if wall is None:
            continue
        regions = {row["frame"]: np.asarray(row["polygon"], np.float32) for row in wall["regions"]}
        views = []
        for view in opening["views"]:
            t = view["frame"]
            if t not in regions:
                continue
            visible = [i for i,p in enumerate(view["uv"]) if p is not None]
            raw = np.float32([view["uv"][i] for i in visible]) * [sw, sh] - .5
            points = cv2.perspectiveTransform(raw[None], np.asarray(mapping[t], float))[0]
            uv = (points + .5) / [w, h]
            hull = cv2.convexHull(regions[t])
            if all(cv2.pointPolygonTest(hull, tuple(p), True) >= -.025 for p in uv):
                corners = [None]*4
                for index,point in zip(visible,uv.tolist()):
                    corners[index] = point
                views.append(dict(frame=t, uv=corners))
        if len(views) < 2 or not any(p is not None for view in views for p in view["uv"][2:]):
            continue
        wall.pop("mode", None)
        wall.setdefault("bounds", wall["regions"])
        wall.setdefault("openings", []).append(dict(id=opening["id"], views=views, evidence=opening["evidence"]))
        passage_ids.add(opening["id"])
        traversal = opening.get("traversal")
        if not traversal or traversal["subject"] not in masks:
            continue
        keys = traversal["keys"]
        frames = [key["frame"] for key in keys]
        mask = masks[traversal["subject"]]
        supported = [t for t in frames if mask[t].sum() >= MIN_AREA]
        zero = next(key["frame"] for key in keys if key["distance"] == 0)
        if not (any(t < zero for t in supported) and any(t >= zero for t in supported)):
            continue
        phases.append(dict(frames=[frames[0], frames[-1]], evidence=traversal["evidence"],
                           relations=[dict(kind="traverses", subject=traversal["subject"],
                                           object=opening["id"], reference_structure=opening["wall"],
                                           basis="inferred", keys=keys,
                                           evidence_frames=supported, evidence=traversal["evidence"])]))
    return passage_ids, phases


def refill_frames(report, annotated, seen, shown, completeness):
    """Unannotated frames for one more VLM pass inside each key-free run that still needs a key,
    ranked by silhouette departure from interpolation times visibility completeness
    (1 complete, .5 cut only by the image border, 0 occluded or shrunken)."""
    wanted = []
    for gap in report.get("gaps_needing_keys", []):
        start, end = gap["frames"]
        options = [t for t in range(start, end + 1) if seen[t] and t not in annotated and completeness.get(t, 0) > 0]
        if not options:
            # Smaller fragments can guide a new source-image query without
            # qualifying as measured pose keys.
            options = [t for t in range(start, end + 1) if seen[t] and t not in annotated]
        if not options:
            continue
        deviation = {int(k): v for k, v in gap["deviation"].items()}
        middle = (start + end) / 2
        # Departure dominates; for a flat profile the run's middle halves it best.
        score = lambda t: (deviation.get(t, 0.) + .1 * (1 - abs(t - middle) / max(end - start, 1))) * max(completeness.get(t, 0), .1)
        ranked = sorted(options, key=score, reverse=True)
        count = min(REFILL_PER_ENTITY - len(wanted), max(1, gap["length"] // (MIN_KEY_GAP + 1)))
        spacing = max(1, gap["length"] // (count + 1))
        chosen = []
        for t in ranked:
            if len(chosen) < count and all(abs(t - c) >= spacing for c in chosen):
                chosen.append(t)
        wanted += chosen
        if len(wanted) >= REFILL_PER_ENTITY:
            break
    return sorted(wanted)


def support_layout(rows, plan, entity_ids, h, w):
    evidence = {s["id"]: s.get("evidence") or s.get("label") for s in plan.get("supports", [])}
    regions = defaultdict(dict)
    for row in rows:
        if row["kind"] != "support" or "geometry_polygon" not in row:
            continue
        polygon = np.clip([center_uv(p, h, w) for p in row["geometry_polygon"]], 0, 1)
        area = abs(cv2.contourArea(polygon.astype(np.float32)))
        frame = int(row["geometry_frame"])
        if area > 1e-5 and area > regions[row["part_id"]].get(frame, (0, None))[0]:
            regions[row["part_id"]][frame] = (area, polygon.tolist())
    layout = []
    for surface, frames in regions.items():
        if surface in entity_ids or not frames:
            continue
        layout.append(dict(id=surface, role="ground", surface_model="auto_ground", semantic_role="support",
                           fit_boundary=False, material="neutral",
                           evidence=evidence.get(surface) or f"VLM support polygons of {surface}.",
                           regions=[dict(frame=t, polygon=frames[t][1]) for t in sorted(frames)]))
    return layout


def contact_frames(category, rows, signs, spec=None, image_hw=None):
    found = defaultdict(dict)
    for row in rows:
        if row["kind"] == "contact" and row["visibility"] != "unknown":
            t = row["geometry_frame"]
            part = contact_part(category, row["part_id"], signs.get(t), spec)
            surface = row.get("related_surface")
            if part and (surface is None or isinstance(surface, str)):
                key = (int(t), surface)
                found[part].setdefault(key, None)
                if image_hw and row.get("geometry_point") is not None:
                    h, w = image_hw
                    uv = center_uv(row["geometry_point"], h, w)
                    if np.isfinite(uv).all() and all(0. <= value <= 1. for value in uv):
                        found[part][key] = uv
    return found


def relations_for(entity, category, rows, signs, shown, surfaces, n_geometry, keyframes, spec=None, *, image_hw=None):
    template = template_for(category, spec)
    contacts = contact_frames(category, rows, signs, spec, image_hw)
    known = set(surfaces)
    only_surface = surfaces[0] if len(surfaces) == 1 else None
    named = {surface for values in contacts.values() for _, surface in values if surface in known}
    inferred_surface = only_surface
    if not inferred_surface and len(named) == 1:
        inferred_surface = next(iter(named))

    def relation(part, surface, basis, frames):
        return dict(kind="supported_by", basis=basis, subject=entity, subject_part=part, object=surface,
                    object_part="surface", subject_anchor=[0, -.5, 0], evidence_frames=frames,
                    **({"contact_scope": "evidence_frames"} if basis == "observed" else {}),
                    evidence=(f"VLM marks {part} touching {surface} on frames {frames}."
                              if basis == "observed" else
                              f"A grounded {category} keeps {part} on {surface} while visible."))

    def observed(part, start, end):
        by_surface = defaultdict(dict)
        for (frame, surface), uv in contacts.get(part, {}).items():
            # Omitted names can be resolved only if there is one available
            # support. An explicit unknown name remains unbound.
            target = surface or only_surface
            if start <= frame <= end and target in known:
                by_surface[target][frame] = uv
        result = []
        for surface in surfaces:
            if surface not in by_surface:
                continue
            witnesses = by_surface[surface]
            frames = sorted(witnesses)
            rel = relation(part, surface, "observed", frames)
            points = [dict(frame=t, uv=witnesses[t]) for t in frames if witnesses[t] is not None]
            if points:
                rel["source_contacts"] = points
                if template.get("contact_patch"):
                    rel["contact_patch"] = template["contact_patch"]
            result.append(rel)
        return result

    phases = []
    if template["grounded"]:
        parts = [p["id"] for p in template["parts"] if p["id"] != "body"] or ["body"]
        for start, end in spans(shown):
            rels = []
            for part in parts:
                measured = observed(part, start, end)
                if measured:
                    rels.extend(measured)
                elif inferred_surface and not any(start <= t <= end for t, _ in contacts.get(part, ())):
                    frames = [t for t in keyframes if start <= t <= end] or [start]
                    rels.append(relation(part, inferred_surface, "inferred", frames))
            if rels:
                phases.append(dict(frames=[start, end], relations=rels,
                                   evidence=f"{entity} is visible with support evidence over frames {start}-{end}."))
    else:
        frames = sorted({t for part in contacts for rel in observed(part, 0, n_geometry - 1)
                         for t in rel["evidence_frames"]})
        clusters = []
        for t in frames:
            if clusters and t - clusters[-1][-1] <= 2 * PHASE_PAD:
                clusters[-1].append(t)
            else:
                clusters.append([t])
        for cluster in clusters:
            start, end = max(0, cluster[0] - PHASE_PAD), min(n_geometry - 1, cluster[-1] + PHASE_PAD)
            rels = [rel for part in sorted(contacts) for rel in observed(part, cluster[0], cluster[-1])]
            phases.append(dict(frames=[start, end], relations=rels,
                               evidence=f"Observed contacts for {entity} near frames {cluster}."))
    return phases


def label(candidates):
    return " + ".join(candidates)


def owner_of(run, entity, candidate):
    own = read_json(run / "sam" / entity / "manifest.json")
    return entity if candidate in own["candidate_ids"] else candidate.rsplit(":", 1)[0]


def selected_masks(run, entity, candidates, shape):
    """Union of the chosen SAM tracks, which may come from several entity queries."""
    union = np.zeros(shape, bool)
    for candidate in candidates:
        owner = owner_of(run, entity, candidate)
        sam = read_json(run / "sam" / owner / "manifest.json")
        with np.load(verify(sam["data"]), allow_pickle=False) as archive:
            ids = archive["ids"].tolist()
            if candidate not in ids:
                raise ValueError(f"{candidate} is not in the SAM manifest of {owner}")
            raw = archive["masks"][ids.index(candidate)]
        if raw.shape != shape:
            raise ValueError(f"SAM masks of {candidate} do not match the geometry grid")
        union |= raw > (.5 if raw.dtype.kind == "f" else 0)
    return union


def merge_candidates(run, entity, candidates, masks, geometry, out, removed_frames=()):
    folder = out / "merged" / entity
    folder.mkdir(parents=True, exist_ok=False)
    merged_id = f"{entity}:merged"
    np.savez_compressed(folder / "masks.npz", masks=masks[None], ids=np.array([merged_id]))
    sources = sorted({owner_of(run, entity, c) for c in candidates})
    write_json(folder / "manifest.json", dict(
        schema="scene_data.merged_observation.v1", entity=entity, candidates=candidates,
        sources=[reference(run / "sam" / s / "manifest.json") for s in sources],
        geometry_manifest=geometry, data=reference(folder / "masks.npz"),
        visibility=masks.any(axis=(1, 2)).tolist(),
        operation="union_with_duplicate_intervals_removed" if removed_frames else "union",
        removed_duplicate_frames=list(removed_frames)))
    return dict(manifest=reference(folder / "manifest.json"), data=reference(folder / "masks.npz"),
                candidate=merged_id)


def compile_run(run, annotations_path, plan_path, recipe_path, out, inherit_path=None, dispatch_path=None):
    annotations, plan, recipe = read_json(annotations_path), read_json(plan_path), read_json(recipe_path)
    metadata = read_json(run / "run.json")
    geometry_path = run / "geometry/manifest.json"
    geometry = reference(geometry_path)
    manifest, bundle = load_bundle(geometry["path"])
    n, h, w = bundle["depth"].shape
    rgb = np.load(verify(manifest["source_rgb"]), mmap_mode="r")
    video = run / "rgb.mp4"
    from tools.scene_data.dispatch_compile import Dispatch
    dispatch = Dispatch(dispatch_path, geometry, n, bundle["original_to_model"], rgb.shape[1:3], (h, w), plan_path)
    modeled = [e["id"] for e in recipe["scene_plan"]["entities"]]
    representations = {e["id"]: e.get("representation", "box") for e in recipe["scene_plan"]["entities"]}
    categories = {e["id"]: e.get("category", "generic") for e in plan["entities"]}
    specs = {e["id"]: e for e in plan["entities"]}
    selections = {row["entity_id"]: row.get("candidate_ids") or [row["candidate_id"]]
                  for row in annotations["selections"] if row.get("candidate_id") is not None}
    rows = defaultdict(list)
    for row in annotations["observations"]:
        rows[row["entity_id"]].append(row)
    inherited = {}
    if inherit_path:
        # A revision pass may drop static background marks it was not asked about;
        # preserve observations at frames and corners that it did not relabel.
        background = {s["id"] for s in plan.get("supports", [])} | {s["id"] for s in plan.get("structures", [])}
        def owner(r):
            return (r["kind"], r["part_id"] if r["kind"] == "support" else r["entity_id"],
                    r["geometry_frame"], r["part_id"] if r["kind"] == "corner" else None)
        present = {owner(r) for r in annotations["observations"]}
        for row in read_json(inherit_path)["observations"]:
            key = owner(row)
            if row["kind"] in ("support", "region", "corner") and key[1] in background and key not in present:
                rows[row["entity_id"]].append(row)
                inherited[key[1]] = inherited.get(key[1], 0) + 1
    report = dict(entities={}, skipped={}, inherited=inherited)
    spatial, rigid, signs_by, bound = [], {}, {}, {}
    source_visibility = {}
    all_masks = {entity: selected_masks(run, entity, selections[entity], (n, h, w))
                 for entity in modeled if entity in selections}
    from tools.scene_data.track_association import resolve_duplicate_tracks
    anchors = {eid: {t for t in [spec.get("query_frame"), *spec.get("additional_visible_frames", [])]
                     if type(t) is int and 0 <= t < n} for eid,spec in specs.items()}
    all_masks, conflicts = resolve_duplicate_tracks(all_masks, anchors)
    removed = defaultdict(set)
    for conflict in conflicts:
        if conflict.get("removed_frames"):
            removed[conflict["loser"]].update(conflict["removed_frames"])
    if conflicts:
        report["duplicate_instance_tracks"] = conflicts
    valid_parts, allowances = {}, {}
    for e, spec in specs.items():
        template = template_for(categories[e], spec) or {}
        plain = list(template.get("landmarks", ()))
        sided = [f"{name}_{side}" for name in template.get("sided_landmarks", ()) for side in ("near", "far")]
        valid_parts[e] = plain + sided
        allowances[e] = template.get("mask_pad", {})
    for axis in dispatch.axis_rows(all_masks, valid_parts, allowances):
        eid, t = axis["entity_id"], axis["geometry_frame"]
        # Prefer a paired observation made in the same source image for axis direction.
        points = dict(zip(axis["parts"], axis["points"])) | axis["extra_landmarks"]
        rows[eid] = [r for r in rows[eid] if not (r["kind"] == "landmark" and r["geometry_frame"] == t
                                              and r["part_id"] in points)]
        for part, uv in points.items():
            rows[eid].append(dict(kind="landmark", part_id=part, geometry_frame=t, tool_priority=True,
                                  geometry_point=(np.asarray(uv) * [w, h] - .5).tolist()))
    for row in dispatch.wall_rows({s["id"] for s in plan.get("structures", []) if s["kind"] in ("wall", "surface")}):
        rows[row["entity_id"]].append(row)
    annotated = defaultdict(set)
    for row in annotations["observations"]:
        annotated[row["entity_id"]].add(row["geometry_frame"])
    refill = {}
    for entity in modeled:
        if entity not in selections:
            report["skipped"][entity] = "no confirmed SAM candidate"
            continue
        masks = all_masks[entity]
        if len(selections[entity]) > 1 or entity in removed:
            bound[entity] = masks
        seen, shown = visibility(masks)
        if not seen.any():
            report["skipped"][entity] = "selected candidate has no visible mask"
            continue
        entity_report = dict(candidate=label(selections[entity]), category=categories.get(entity, "generic"),
                             observed_frames=int(seen.sum()))
        extents = {r["geometry_frame"]: r["geometry_box_xyxy"] for r in rows[entity]
                   if r["kind"] == "extent" and "geometry_box_xyxy" in r}
        intervals = unseen_intervals(masks, seen, shown, entity)
        source_visibility[entity] = (seen, intervals)
        frames = key_frames(seen, shown, masks, extents)
        keys = []
        for t in frames:
            box = edges_box(masks[t], h, w)
            note = f"Confirmed SAM candidate {label(selections[entity])} mask on geometry frame {t}"
            if t in extents:
                x0, y0 = center_uv(extents[t][:2], h, w)
                x1, y1 = center_uv(extents[t][2:], h, w)
                box = [min(box[0], x0), min(box[1], y0), max(box[2], x1), max(box[3], y1)]
                note += " joined with the VLM full-extent box for its hidden part"
            box = [float(np.clip(v, 0, 1)) for v in box]
            anchor = center_uv(anchor_point(masks[t], geometry_gray(rgb, bundle, t, w, h)), h, w)
            keys.append(dict(frame=t, box=box, anchor=anchor, evidence=note + "."))
        item = dict(id=entity, kind="box", keyframes=keys)
        category = categories.get(entity)
        if representations.get(entity) == "two_hinge_human":
            item = human_spatial(entity, rows[entity], masks, seen, shown, h, w, entity_report)
        if intervals:
            item["unseen_intervals"] = intervals
        if representations.get(entity) != "two_hinge_human" and template_for(category, specs.get(entity)):
            others = {e: m for e, m in all_masks.items() if e != entity}
            complete, partial, truncated = complete_frames(entity, masks, others, seen, shown, extents)
            entity_report.update(complete_frames=complete, incomplete_frames={str(k): v for k, v in partial.items()},
                                 truncated_sides=truncated)
            pose, signs = rigid_pose(entity, category, rows[entity], masks, seen, shown, h, w, entity_report,
                                     complete, truncated, specs.get(entity))
            signs_by[entity] = signs
            if pose:
                pose["object_sfm"] = True
                item["rigid_pose"] = pose
                rigid[entity] = (category, shown, frames)
            cut = {item["frame"] for item in truncated}
            completeness = {t: (.5 if touches_border(masks[t]) or t in cut else 1.) for t in complete}
            wanted = refill_frames(entity_report, annotated[entity], seen, shown, completeness)
            if wanted:
                refill[entity] = wanted
        entity_report.update(keyframes=frames, unseen=[i["frames"] for i in intervals])
        report["entities"][entity] = entity_report
        spatial.append(item)
    if not spatial:
        raise ValueError("No modeled entity has a confirmed visible SAM candidate")
    bent = dispatch.apply_representations(spatial, all_masks)
    for eid in bent | set(dispatch.report["applied"]):
        spec = next(e for e in spatial if e["id"] == eid)
        report["entities"][eid]["rigid_keys"] = [key["frame"] for key in spec.get("rigid_pose", {}).get("keys", [])]
        if eid in bent:
            rigid.pop(eid, None)
        refill.pop(eid, None)
    if dispatch_path:
        report["tool_dispatch"] = dispatch.report
    common = dict(geometry=geometry, reviewer=REVIEWER, analysis=plan["analysis"],
                  coordinate_space="normalized_image_edges", image_hw=[int(h), int(w)])
    out = new_run(out)
    bound = {e: merge_candidates(run, e, selections[e], masks, geometry, out, sorted(removed[e]))
             for e, masks in bound.items()}
    written = {}
    all_rows = [r for values in rows.values() for r in values]
    layout = support_layout(all_rows, plan, set(modeled), h, w)
    occupied = np.any(list(all_masks.values()), axis=0) if all_masks else None
    image = lambda t: cv2.warpPerspective(np.rint(np.clip(rgb[int(bundle["frame_indices"][t])], 0, 1) * 255).astype(np.uint8),
                                          np.asarray(bundle["original_to_model"][t], float), (w, h))
    walls, shapes, background = background_structures(rows, plan, set(modeled) | {p["id"] for p in layout}, h, w,
                                                      occupied, image)
    report["structures"] = background
    shape_regions = {s["entity"]: s.pop("_regions") for s in shapes}
    strips = {s["entity"]: s.pop("_strips") for s in shapes}
    strips = {k: interpolate_strips(v) for k, v in strips.items() if v}
    dispatch.bind_member_ends(strips)
    for shape in shapes:
        member_tracks = strips.get(shape["entity"], {})
        centers = {part["id"]: part for part in shape["parts"]}
        keyframes = {key["frame"]: key for key in shape["keyframes"]}
        for t, rows in member_tracks.items():
            for row in rows:
                if "observed_ends" not in row:
                    continue
                part = centers[row["id"]]
                marks = row["observed_ends"]
                ends = []
                for end, side in (("top", .5), ("bottom", -.5)):
                    local = list(part["center"])
                    local[1] += side * part["size"][1]
                    if np.all(np.abs(local) <= .500001):
                        ends.append(dict(local=local, uv=marks[end]))
                # An extrapolated member keeps its observed ends on the strip,
                # where dedicated part refinement can use them.
                if ends:
                    key = keyframes.setdefault(t, dict(frame=t, corners=[], evidence=marks["evidence"]))
                    key["corners"].extend(ends)
        shape["keyframes"] = [keyframes[t] for t in sorted(keyframes)]
    order_phases, order_report = depth_order(all_masks, bundle["depth"], walls, shape_regions, h, w, n, strips)
    report["depth_order"] = order_report
    for plane in walls:
        if plane["id"] in order_report["backdrops"]:
            plane["mode"] = "perspective"
            plane["bounds"] = plane["regions"]
        if plane["role"] == "surface":
            # Fit the near face where its boundary actually hides an actor. A
            # wide outline away from the event can sample a different terrain face.
            frames = {t for entity in all_masks for t in order_report.get(f"{plane['id']}>{entity}", [])}
            local = [row for row in plane["regions"] if row["frame"] in frames]
            if len(local) >= 2:
                plane["regions"] = plane["bounds"] = local
                background[plane["id"]]["fit_frames"] = sorted(frames)
    opening_plan = dict(plan, passages=dispatch.opening_proposals(
        plan, {p["id"] for p in walls if p["role"] == "wall"}, set(all_masks)))
    passage_ids, traversal_phases = opening_phases(opening_plan, walls, all_masks, bundle["original_to_model"],
                                                   rgb.shape[1:3], (h, w))
    active_masks = {eid: all_masks[eid] for eid in {e["id"] for e in spatial}}
    part_ids = {shape["entity"]: [part["id"] for part in shape["parts"]] for shape in shapes}
    for item in spatial:
        part_ids[item["id"]] = [part["id"] for part in item.get("rigid_pose", {}).get("parts", [])]
    from scene_baseline.articulated_proxy_v15 import HUMAN_IDS
    contact_subjects = {}
    contact_targets = {shape["entity"]: [part["id"] for part in shape["parts"] if part["kind"] == "box"]
                       for shape in shapes}
    for item in spatial:
        eid = item["id"]
        if item["kind"] == "two_hinge_human":
            contact_subjects[eid] = HUMAN_IDS
        elif "axis_bend" not in item:
            parts = part_ids[eid] or ["occupancy"]
            contact_subjects[eid] = parts
            contact_targets[eid] = parts
    report["part_support_options"] = dict(subjects=contact_subjects, surfaces=contact_targets)
    solid = {p["id"] for p in layout + walls if p.get("mode") != "perspective"} | {s["entity"] for s in shapes}
    order_phases = [*order_phases, *dispatch.occlusion_phases(active_masks, solid, part_ids, order_phases, strips)]
    order_phases = [phase for phase in order_phases if phase["relations"]]
    from tools.scene_data.observation_timeline import compile_transitions, frame_observations, relation_timeline
    order_phases, occlusions = relation_timeline(order_phases, n)
    from scene_baseline.continuous_crop import crop_spans
    observations = {}
    static_regions = dict(shape_regions)
    for plane in walls:
        if plane.get("mode") != "perspective":
            static_regions[plane["id"]] = {row["frame"]: row["polygon"] for row in plane["regions"]}
    for item in spatial:
        eid = item["id"]
        seen, intervals = source_visibility[eid]
        compile_transitions(item, active_masks, occlusions, static_regions)
        frames = frame_observations(eid, all_masks[eid], seen, intervals, occlusions)
        observations[eid] = frames
        crops = crop_spans(all_masks[eid] & np.asarray(seen)[:,None,None])
        if crops:
            item["continuous_crop_spans"] = crops
        for key in item["keyframes"]:
            if "amodal_box" in key and frames[key["frame"]]["state"] == "visible":
                frames[key["frame"]]["state"] = "partially_visible"
        if item["kind"] == "two_hinge_human":
            mark_human_occlusions(item, frames, h, w)
    actions = plan.get("actions", [])
    dispatch.image_tracks(actions, spatial, active_masks, observations)
    directional = {eid for eid, category in categories.items()
                   if (template_for(category, specs.get(eid)) or {}).get("physical_front")}
    dispatch.facing_tracks(actions, spatial, observations, directional)
    spatial_doc = dict(schema="scene_baseline.spatial_hypotheses.v1", source_video_sha256=sha256(video),
                       entities=spatial, source_observations=observations, repeated_member_tracks=strips, **common)
    from scene_baseline.temporal_occupancy import validate as validate_spatial
    validate_spatial(spatial_doc, geometry, (n, h, w), modeled)
    layout += walls
    if layout or shapes:
        structure = dict(schema="scene_baseline.structure_hypotheses.v1", source_video=reference(video),
                         camera=dict(mode="estimated", evidence=plan["camera_evidence"]),
                         layout=layout, shapes=shapes, **common)
        from scene_baseline.structure_refinement import validate as validate_structure
        validate_structure(structure, geometry, video, (n, h, w), modeled)
        write_json(out / "structure_hypotheses.json", structure)
        written["structure"] = "structure_hypotheses.json"
    surfaces = [p["id"] for p in layout if p["role"] == "ground"]
    wall_ids = {p["id"] for p in walls if p["role"] == "wall" and p.get("mode") != "perspective"}
    phases, terrains = [], set()
    if surfaces:
        for entity, (category, shown, frames) in rigid.items():
            entity_phases = relations_for(entity, category, rows[entity], signs_by[entity], shown,
                                          surfaces, n, frames, specs.get(entity), image_hw=(h, w))
            phases.extend(entity_phases)
            terrains.update(rel["object"] for phase in entity_phases for rel in phase["relations"])
    human_supports = dispatch.support_phases(
        {item["id"] for item in spatial if item["kind"] == "two_hinge_human"}, set(surfaces), active_masks)
    terrains.update(rel["object"] for phase in human_supports for rel in phase["relations"])
    part_supports = dispatch.part_support_phases(actions, contact_subjects, contact_targets, active_masks, shape_regions)
    terrains.update(rel["object"] for phase in part_supports for rel in phase["relations"] if rel["object"] not in active_masks)
    report["part_support_count"] = sum(len(rel["evidence_frames"]) for phase in part_supports for rel in phase["relations"])
    from tools.scene_data.observed_passages import observed_passages
    member_passages = observed_passages(spatial, strips, occlusions)
    phases += order_phases + traversal_phases + human_supports + part_supports + member_passages
    report["member_passage_count"] = len(member_passages)
    from tools.scene_data.action_constraints import build_ledger, finite_observations
    missing = {}
    finite = finite_observations(actions, dispatch, spatial, shapes, active_masks, missing)
    if actions:
        spatial_doc["action_ledger"] = build_ledger(actions, phases, spatial, finite, missing)
        report["action_coverage"] = spatial_doc["action_ledger"]
    if finite:
        spatial_doc["finite_observations"] = finite
    write_json(out / "spatial_hypotheses.json", spatial_doc)
    written["spatial"] = "spatial_hypotheses.json"
    background_members = sorted({r["subject"] for p in order_phases for r in p["relations"]
                                 if r["subject"] not in all_masks}
                                | {r["object"] for p in order_phases for r in p["relations"]
                                   if r["object"] not in all_masks and r["kind"] != "in_front_of"})
    if finite and not phases:
        windows = [t for item in finite.values() for row in item["stations"] for t in
                   (row["samples"][0]["frame"], row["samples"][1]["frame"])]
        phases.append(dict(frames=[min(windows),max(windows)], relations=[],
                           evidence="Deferred source endpoint fit for finite crossing."))
    if phases:
        claims = [c for c in plan["prompt_assessment"] if c.get("quote") and c["quote"] in recipe["source_prompt"]]
        if not claims:
            claims = [dict(quote=recipe["source_prompt"], status="unknown",
                           evidence="No verbatim planner claim survived; the prompt is left unassessed.")]
        involved = {r[k] for p in phases for r in p["relations"] for k in ("subject", "object") if r.get(k)}
        involved.update(item["subject"] for item in finite.values())
        members = [dict(entity=e, adjust=["root", "tilt"]) for e in rigid]
        members += [dict(entity=e, adjust=["root", "axis_shape", "section_size"] if e in bent else ["root"])
                    for e in active_masks if e not in rigid and e in involved]
        members += [dict(entity=t, adjust=[]) for t in sorted(terrains | set(background_members))
                    if t not in {m["entity"] for m in members}]
        interaction = dict(schema="scene_baseline.interaction_hypotheses.v1", recipe=reference(recipe_path),
                           source_video=reference(video), geometry=geometry, reviewer=REVIEWER,
                           analysis=plan["analysis"], prompt_assessment=claims,
                           groups=[dict(id="whole_scene", members=members, phases=phases,
                                        evidence="Proxies follow their observed support surfaces and the "
                                                 "depth order seen where their silhouettes meet.")])
        from scene_baseline.interaction_refinement import validate as validate_interaction
        validate_interaction(interaction, recipe_path, video, geometry_path,
                             set(modeled) | {p["id"] for p in layout} | set(shape_regions),
                             metadata["frames"], passage_ids, wall_ids)
        write_json(out / "interaction_hypotheses.json", interaction)
        written["interaction"] = "interaction_hypotheses.json"
    write_json(out / "candidate_selection.json",
               dict(schema="scene_data.candidate_selection.v1",
                    selections={e: bound.get(e, selections[e][0]) for e in modeled if e in selections},
                    annotations=reference(annotations_path)))
    written["candidate_selection"] = "candidate_selection.json"
    report.update(schema="scene_data.compile_report.v1", written=written, layout=surfaces, refill=refill,
                  inputs=dict(run=str(run), annotations=reference(annotations_path), plan=reference(plan_path),
                              recipe=reference(recipe_path)), producer=reference(__file__))
    return out, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", required=True, type=Path, help="model_out/<id>_n50")
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--recipe", required=True, type=Path, help="Frozen model_out/recipe.json")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--inherit", type=Path, help="Earlier annotations whose support/structure marks fill gaps")
    parser.add_argument("--dispatch", type=Path, help="Validated source tool proposals for this plan")
    args = parser.parse_args()
    start = time.perf_counter()
    out, report = compile_run(inside(args.source_run), inside(args.annotations), inside(args.plan),
                              inside(args.recipe), args.out,
                              inside(args.inherit) if args.inherit else None,
                              inside(args.dispatch) if args.dispatch else None)
    report["timing_s"] = time.perf_counter() - start
    write_json(out / "report.json", report)
    print(out / "report.json")


if __name__ == "__main__":
    main()
