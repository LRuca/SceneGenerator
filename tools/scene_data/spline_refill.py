"""Target missing deformable-body tracks around source-local interactions."""
from collections import defaultdict

import numpy as np


def targets(spatial, interactions, budget=6):
    witnesses = defaultdict(set)
    for group in interactions.get("groups", ()):
        for phase in group["phases"]:
            for relation in phase["relations"]:
                if not relation.get("enforce_local_order") or relation["kind"] != "occludes":
                    continue
                for actor in ("subject", "object"):
                    witnesses[relation[actor]].update(row["frame"] for row in relation.get("source_regions", ()))
            for passage in phase.get("passage_events", ()):
                for crossing in passage["crossings"]:
                    witnesses[passage["subject"]].update(crossing["frames"])
    rows = []
    for entity in spatial["entities"]:
        eid = entity["id"]
        bend = entity.get("axis_bend", {})
        times = sorted({row["frame"] for row in bend.get("track_keys", ())})
        if bend.get("model") != "spline" or not witnesses[eid]:
            continue
        threshold = max(3, float(np.median(np.diff(times)))*1.5) if len(times) > 1 else 3
        candidates = []
        for start, end in zip(times, times[1:]):
            local = [t for t in witnesses[eid] if start < t < end]
            if end-start <= threshold or not local:
                continue
            for t in range(start+1, end):
                if min(abs(t-witness) for witness in local) <= 1:
                    candidates.append((t in local, min(t-start, end-t), t))
        selected = [t for _, _, t in sorted(candidates, reverse=True)]
        keys = sorted([*bend.get("keys", ()), *bend.get("review_keys", ())], key=lambda row: row["frame"])
        observed_sections = {row["frame"] for row in keys if "section_width" in row}
        section_frames = []
        if len(observed_sections) < 3:
            eligible = [row["frame"] for row in keys if row["frame"] not in observed_sections
                        and row.get("visible_span", [0., 1.])[0] < .5 < row.get("visible_span", [0., 1.])[1]]
            while eligible and len(section_frames) < budget:
                anchors = observed_sections | set(section_frames)
                t = max(eligible, key=lambda t: (min((abs(t-u) for u in anchors), default=0),
                                                  -min(abs(t-u) for u in witnesses[eid])))
                section_frames.append(t)
                eligible.remove(t)
        offered = list(dict.fromkeys([*section_frames[:max(1, budget//2)], *selected, *section_frames]))[:budget]
        if offered:
            request = dict(entity=eid, frames=sorted(offered),
                           landmarks={name: item["station"] for name,item in bend["landmarks"].items()})
            sections = sorted(set(section_frames).intersection(offered))
            if sections:
                request["section_frames"] = sections
            rows.append(request)
    return rows[:2]


def merge_samples(previous, proposals, requests):
    """Add source frames to the existing axis without replacing its identities or pose keys."""
    requested = {row["entity"]: row for row in requests}
    by_entity = {row["entity"]: row for row in proposals if row.get("representation") == "spline"
                 and isinstance(row.get("entity"), str)}
    result = []
    for spec in previous:
        actor = spec.get("entity")
        if spec.get("representation") != "spline" or not isinstance(actor, str) or actor not in requested:
            result.append(spec)
            continue
        earlier = [row for row in spec.get("samples", ()) if isinstance(row, dict)]
        known = {row["frame"]: i for i, row in enumerate(earlier) if type(row.get("frame")) is int}
        request = requested[actor]
        section_frames = set(request.get("section_frames", ()))
        names = {row.get("id") for row in spec.get("landmarks", ())
                 if isinstance(row, dict) and isinstance(row.get("id"), str)}
        added = []
        returned = by_entity.get(actor, {}).get("samples")
        for frame in returned if isinstance(returned, list) else ():
            if not isinstance(frame, dict) or type(frame.get("frame")) is not int:
                continue
            t = frame["frame"]
            if type(t) is not int or t not in request["frames"]:
                continue
            segment = frame.get("section_segment")
            if t in known:
                index = known[t]
                if index < len(earlier) and t in section_frames and isinstance(segment, list):
                    old = earlier[index]
                    if "section_segment" not in old:
                        earlier[index] = dict(old, section_segment=segment)
                continue
            if not isinstance(frame.get("tracks"), dict):
                continue
            named = {name: uv for name, uv in frame["tracks"].items() if name in names}
            if named:
                known[t] = len(earlier) + len(added)
                added.append(dict(frame, tracks=named))
        result.append(dict(spec, samples=[*earlier, *added], refill_frames=[row["frame"] for row in added]))
    return result
