"""Compile source-bracketed tracked crossings of repeated static structure."""
from collections import defaultdict

import cv2
import numpy as np


def distance_to_member(t, point, member, strips):
    parts = strips[t]
    polygons = [np.asarray(part["polygon"]) for part in parts]
    index = [part["id"] for part in parts].index(member)
    corners = polygons[index]
    top, foot = corners[2:].mean(0), corners[:2].mean(0)
    vertical = top - foot
    normal = np.array([-vertical[1], vertical[0]])
    norm = np.linalg.norm(normal)
    across = (polygons[-1] - polygons[0]).mean(0)
    if norm < 1e-5 or abs(across @ normal) < 1e-5:
        return None
    relative = np.asarray(point) - foot
    if not -.15 <= relative @ vertical / (norm * norm) <= 1.15:
        return None
    return relative @ normal / norm * np.sign(across @ normal)


def source_side(point, landmark, relations):
    """Use named local evidence, or a source patch at this particular station."""
    matching = []
    for t, side, name, polygon in relations:
        if name is not None:
            if name == landmark:
                matching.append((t, side, 2))
            continue
        if polygon is None:
            continue
        contour = np.asarray(polygon, np.float32)
        distance = cv2.pointPolygonTest(contour, tuple(map(float, point(t))), True)
        # A section center can be just outside its visible fringe.
        if distance >= -.025:
            matching.append((t, side, 1))
    return matching


def observed_passages(spatial, strips, occlusions, *, allow_side_only=()):
    """Require a named track on both sides of a member and local source depth order."""
    phases = []
    for item in spatial:
        axis = item.get("axis_bend", {})
        if axis.get("model") != "spline":
            continue
        eid = item["id"]
        tracks = defaultdict(list)
        observed = defaultdict(list)
        for key in axis.get("track_keys", []):
            for name, uv in zip(key["landmarks"], key["points"]):
                tracks[name].append((key["frame"], uv))
        for (back, t), relations in occlusions.items():
            for rel in relations:
                if back == eid and rel.get("subject_part"):
                    observed[(rel["subject"], rel["subject_part"])].append((t, "far", rel.get("object_landmark"), rel.get("polygon")))
                elif rel["subject"] == eid and rel.get("object_part"):
                    observed[(back, rel["object_part"])].append((t, "near", rel.get("subject_landmark"), rel.get("polygon")))
        for obstacle, frames in strips.items():
            candidates = []
            for part in dict.fromkeys(row["id"] for rows in frames.values() for row in rows):
                relations = observed[(obstacle, part)]
                if not relations:
                    continue
                for name, points in tracks.items():
                    pixels = dict(points)
                    ordered = [(t, distance_to_member(t, uv, part, frames)) for t, uv in points if t in frames
                               and any(row["id"] == part for row in frames[t])]
                    for (lo, before), (hi, after) in zip(ordered, ordered[1:]):
                        if before is None or after is None or before * after >= 0:
                            continue
                        if any(row["frames"][0] <= hi and row["frames"][1] >= lo
                               for row in item.get("unseen_intervals", ())):
                            continue
                        crossing = (lo * abs(after) + hi * abs(before))/(abs(before) + abs(after))
                        local = [row for row in relations if lo <= row[0] <= hi]
                        position = lambda t: ((hi-t)*np.asarray(pixels[lo]) + (t-lo)*np.asarray(pixels[hi]))/(hi-lo)
                        matching = source_side(position, name, local)
                        nearest = sorted((-weight, abs(t-crossing), side, t)
                                         for t, side, weight in matching if abs(t-crossing) <= min(3, (hi-lo)/2))
                        if not nearest:
                            continue
                        quality, distance, side, observed_at = nearest[0]
                        if any(q == quality and d <= distance+1 and other != side for q, d, other, _ in nearest):
                            continue
                        candidates.append((quality, hi-lo, lo, hi, part, name, before, side, observed_at, False))
                    for t, side, witness_landmark, polygon in relations:
                        if ((obstacle, part, t) not in allow_side_only or witness_landmark != name
                                or polygon is None or t not in pixels or t not in frames):
                            continue
                        prior = [(f, d) for f, d in ordered if f < t and d is not None]
                        if not prior:
                            continue
                        region = np.asarray(polygon, np.float32)
                        width = max(.008, float(np.ptp(region[:,0])))
                        if cv2.pointPolygonTest(region, tuple(map(float, pixels[t])), True) < -.25*width:
                            continue
                        crossing = distance_to_member(t, pixels[t], part, frames) if any(
                            row["id"] == part for row in frames[t]) else None
                        lo, before = prior[-1]
                        if (crossing is None or abs(crossing) > width or abs(before) < 1.5*width
                                or any(row["frames"][0] <= t and row["frames"][1] >= lo
                                       for row in item.get("unseen_intervals", ()))):
                            continue
                        candidates.append((-2, t-lo, lo, t, part, name, before, side, t, True))
            groups = defaultdict(list)
            for quality, _, lo, hi, part, name, before, side, observed_at, side_only in sorted(
                    candidates, key=lambda row: (row[-1], *row[:-1])):
                direction = "x" if before < 0 else "-x"
                groups[part, direction, side].append((quality, lo, hi, name, observed_at, side_only))
            for (part, direction, side), hits in sorted(groups.items()):
                # Multiple inconsistent sides are separate source candidates.
                crosses = {}
                for quality, lo, hi, name, t, side_only in hits:
                    crossing = dict(part="occupancy", landmark=name, frames=[lo, hi],
                                    witness_frame=t, witness_strength=-quality)
                    if side_only:
                        crossing["side_only"] = True
                    crosses.setdefault(name, crossing)
                windows = sorted(crosses.values(), key=lambda row: sum(row["frames"]))
                windows = [r for i, r in enumerate(windows)
                           if i == 0 or r.get("side_only") or windows[i-1].get("side_only")
                           or r["frames"][1] > windows[i-1]["frames"][0]]
                phase = [min(r["frames"][0] for r in windows), max(r["frames"][1] for r in windows)]
                evidence = f"Named source stations constrain the projected member {obstacle}/{part} with local {side} evidence."
                event = dict(subject=eid, object=obstacle, object_part=part, axis=direction,
                             side=side, crossings=windows, evidence=evidence, source_candidate=True)
                phases.append(dict(frames=phase, passage_events=[event], relations=[], evidence=evidence))
    return phases
