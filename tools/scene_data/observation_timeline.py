"""Separate source observations from the occupancy inferred by a scene solver."""
from collections import defaultdict

import numpy as np


def relation_timeline(phases, frame_count):
    """Keep each measured local relationship at its own time and scope."""
    evidence = defaultdict(list)
    bounded = []
    for phase in phases:
        for relation in phase["relations"]:
            if relation["kind"] != "occludes" or relation["basis"] != "observed":
                bounded.append(dict(phase, relations=[relation]))
                continue
            frames = sorted(set(relation["evidence_frames"]))
            regions = {item["frame"]: item for item in relation.get("source_regions", [])}
            runs = np.split(frames, np.flatnonzero(np.diff(frames) > 1) + 1) if frames else []
            for run in runs:
                times = run.tolist()
                if times[0] < 0 or times[-1] >= frame_count:
                    raise ValueError("Occlusion evidence frame outside source")
                local = dict(relation, evidence_frames=times)
                if regions:
                    local["source_regions"] = [regions[t] for t in times if t in regions]
                bounded.append(dict(phase, frames=[times[0], times[-1]], relations=[local]))
                for t in times:
                    row = {name: value for name, value in relation.items() if name in (
                        "subject", "object", "subject_part", "object_part", "subject_landmark",
                        "object_landmark", "evidence", "basis", "enforce_local_order")}
                    if t in regions:
                        row["polygon"] = regions[t]["polygon"]
                    evidence[(relation["object"], t)].append(row)
    return bounded, evidence


def frame_observations(entity, masks, seen, intervals, occlusions):
    unknown = {t: row["basis"] for row in intervals for t in range(row["frames"][0], row["frames"][1] + 1)}
    frames = []
    for t, visible in enumerate(seen):
        relations = occlusions.get((entity, t), [])
        mask = masks[t]
        borders = [side for side, edge in (("left", mask[:, 0]), ("right", mask[:, -1]),
                                          ("top", mask[0]), ("bottom", mask[-1])) if edge.any()]
        if visible:
            state = "partially_occluded" if relations else "visible"
        else:
            state = "fully_occluded" if relations else "unknown"
        frames.append(dict(frame=t, state=state, visible_pixels=int(mask.sum()), mask_source="sam",
                           possible_crop_sides=borders, absence_hypothesis=unknown.get(t),
                           occluders=relations))
    return frames


def review_focus(observations, bends, interactions, events):
    """Transitions, locations of measured relations, and failed fitted projections."""
    priorities, transitions, gaps, subjects, obstacles = [], [], [], set(bends), set()
    detailed = bool(bends)
    for row in events:
        event = row.get("event", {})
        if row.get("kind") != "occludes" or event.get("basis") != "observed":
            continue
        for frame in row["frames"]:
            if frame["frame"] in event.get("evidence_frames", ()) and (
                    not frame.get("projected_overlap") or not frame.get("subject_in_front")):
                priorities.append(frame["frame"])
                subjects.add(event["object"])
                obstacles.add(event["subject"])
    for eid, frames in observations.items():
        missing = np.flatnonzero([row.get("absence_hypothesis") == "unresolved_path" for row in frames])
        for gap in np.split(missing, np.flatnonzero(np.diff(missing) > 1) + 1):
            if len(gap) and gap[0] > 0 and gap[-1] + 1 < len(frames):
                if frames[gap[0]-1]["visible_pixels"] and frames[gap[-1]+1]["visible_pixels"]:
                    gaps.append((len(gap), [int(gap[0]-1), int(gap[len(gap)//2]), int(gap[-1]+1)]))
                    subjects.add(eid)
                    detailed = True
        previous = None
        for row in frames:
            blockers = {r["subject"] for r in row["occluders"]}
            state = row["state"], blockers
            if previous is not None and state != previous and (
                    blockers or previous[1] or row.get("absence_hypothesis") == "unresolved_path"):
                t = row["frame"]
                transitions.extend((t, t - 1))
                subjects.add(eid)
                obstacles.update(blockers | previous[1])
                detailed = True
            previous = state
    for group in interactions:
        for phase in group["phases"]:
            for relation in phase["relations"]:
                if relation["kind"] in ("supported_by", "traverses") and relation["basis"] == "observed":
                    subjects.add(relation["subject"])
                    obstacles.add(relation["object"])
    for spec in bends.values():
        transitions.extend(key["frame"] for key in spec["axis_bend"]["review_keys"])
    bracket = max(gaps, default=(0, []))[1]
    focus = list(dict.fromkeys(bracket + priorities[:3] + transitions + priorities[3:]))[:6]
    return subjects, obstacles, focus, detailed or bool(priorities)
