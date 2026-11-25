"""Compile source-bracketed tracked crossings of repeated static structure."""
from collections import defaultdict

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


def observed_passages(spatial, strips, occlusions):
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
                    observed[(rel["subject"], rel["subject_part"])].append((t, "far"))
                elif rel["subject"] == eid and rel.get("object_part"):
                    observed[(back, rel["object_part"])].append((t, "near"))
        for obstacle, frames in strips.items():
            candidates = []
            for member in next(iter(frames.values()), []):
                part = member["id"]
                relations = observed[(obstacle, part)]
                if not relations:
                    continue
                for name, points in tracks.items():
                    ordered = [(t, distance_to_member(t, uv, part, frames)) for t, uv in points if t in frames
                               and any(row["id"] == part for row in frames[t])]
                    for (lo, before), (hi, after) in zip(ordered, ordered[1:]):
                        if before is None or after is None or before * after >= 0:
                            continue
                        if any(row["frames"][0] <= hi and row["frames"][1] >= lo
                               for row in item.get("unseen_intervals", ())):
                            continue
                        crossing = (lo * abs(after) + hi * abs(before))/(abs(before) + abs(after))
                        nearest = sorted((abs(t-crossing), side, t) for t, side in relations if lo <= t <= hi)
                        if not nearest or nearest[0][0] > min(3, (hi-lo)/2):
                            continue
                        if any(distance <= nearest[0][0] + 1 and side != nearest[0][1]
                               for distance, side, _ in nearest):
                            continue
                        _, side, observed_at = nearest[0]
                        candidates.append((hi-lo, lo, part, name, hi, before, side, observed_at))
            emitted = set()
            for _, lo, part, name, hi, before, side, observed_at in sorted(candidates):
                if part in emitted:
                    continue
                emitted.add(part)
                evidence = (f"Source track {eid}/{name} crosses the projected axis of "
                            f"{obstacle}/{part} between frames {lo} and {hi}. "
                            f"Local source occlusion on frame {observed_at} places it on the {side} side.")
                event = dict(subject=eid, object=obstacle, object_part=part, axis="x" if before < 0 else "-x",
                             side=side, crossings=[dict(part="occupancy", landmark=name, frames=[lo, hi])],
                             evidence=evidence)
                phases.append(dict(frames=[lo, hi], passage_events=[event], relations=[], evidence=evidence))
    return phases
