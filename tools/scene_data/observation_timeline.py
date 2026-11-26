"""Separate source observations from the occupancy inferred by a scene solver."""
from collections import defaultdict

import numpy as np

from scene_baseline.source_visibility_constraints import source_occlusion_counts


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
            overlap, front = source_occlusion_counts(frame)
            if frame["frame"] in event.get("evidence_frames", ()) and (not overlap or front * 2 < overlap):
                priorities.append(frame["frame"])
                subjects.add(event["object"])
                obstacles.add(event["subject"])
                obstacles.update(frame.get("source_region_occluders", {}))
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


def compile_transitions(item, masks, occlusions, static_regions):
    """Compile each source-witnessed side of a visibility gap independently."""
    import cv2

    from tools.scene_data.compile_hypotheses import edges_box, polygon_mask

    eid = item["id"]
    mask = masks[eid]
    n, h, w = mask.shape
    for gap in item.get("unseen_intervals", ()):
        start, end = gap["frames"]
        if gap["basis"] != "unresolved_path":
            continue
        generated = {}
        for name, boundary, sign in (("disappearance", start, -1), ("reappearance", end, 1)):
            frame = boundary + sign
            if not 0 <= frame < n or mask[frame].sum() < 12:
                continue
            target = edges_box(mask[frame], h, w)
            candidates = {r["subject"]: r for t in (frame, boundary)
                          for r in occlusions.get((eid, t), ())}
            bands = cv2.dilate(mask[frame].astype("uint8"), np.ones((9, 9), np.uint8)).astype(bool)
            # Nearby source scene regions can participate in the union when they
            # have already been observed occluding this subject at this boundary.
            for t in (frame + sign, frame + 2*sign, frame + 3*sign):
                for rel in occlusions.get((eid, t), ()):
                    front = rel["subject"]
                    if front in static_regions and frame in static_regions[front]:
                        area = polygon_mask(static_regions[front][frame], h, w)
                        if (bands & area).any():
                            candidates.setdefault(front, rel)
            foreground = {}
            for front, relation in candidates.items():
                if front in masks:
                    area = masks[front][frame]
                elif "polygon" in relation:
                    area = polygon_mask(relation["polygon"], h, w)
                elif front in static_regions and frame in static_regions[front]:
                    area = polygon_mask(static_regions[front][frame], h, w)
                else:
                    continue
                score = np.count_nonzero(bands & area)
                if score:
                    foreground[front] = (score, edges_box(area, h, w))
            if not foreground:
                continue
            primary = max(foreground, key=lambda front: foreground[front][0])
            _, front = foreground[primary]
            # The visible target is next to one of the blocker silhouette's edges.
            edges = [abs(target[2]-front[0]), abs(target[3]-front[1]),
                     abs(target[0]-front[2]), abs(target[1]-front[3])]
            side = ("left", "top", "right", "bottom")[int(np.argmin(edges))]
            samples = [dict(frame=boundary, visible_box=None, partial=False)]
            for delta in (1, 2, 3):
                t = boundary + sign*delta
                if not 0 <= t < n or mask[t].sum() < 12:
                    break
                samples.append(dict(frame=t, visible_box=edges_box(mask[t], h, w), partial=delta == 1))
            generated[name] = dict(cause="occluder", side=side, occluder=primary,
                                   occluders=sorted(foreground), samples=sorted(samples, key=lambda r: r["frame"]),
                                   evidence=f"Source silhouette and foreground boundary bracket {name} at frame {boundary}.")
        if len(generated) == 2:
            gap.update(generated, basis="occluded",
                       evidence="Source silhouette disappearance and reappearance have foreground witnesses.")
        elif generated:
            gap.update(generated)
