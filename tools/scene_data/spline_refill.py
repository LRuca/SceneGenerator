"""Target missing deformable-body tracks around source-local interactions."""
from collections import defaultdict

import numpy as np


def targets(spatial, interactions, budget=6):
    repeated = spatial.get("repeated_member_tracks", {})
    witnesses = defaultdict(set)
    for group in interactions.get("groups", ()):
        for phase in group["phases"]:
            for relation in phase["relations"]:
                if not relation.get("enforce_local_order") or relation["kind"] != "occludes":
                    continue
                for actor, fixture in (("subject", "object"), ("object", "subject")):
                    if relation[fixture] in repeated:
                        witnesses[relation[actor]].update(row["frame"] for row in relation.get("source_regions", ()))
    rows = []
    for entity in spatial["entities"]:
        eid = entity["id"]
        bend = entity.get("axis_bend", {})
        times = sorted({row["frame"] for row in bend.get("track_keys", ())})
        if bend.get("model") != "spline" or len(times) < 2 or not witnesses[eid]:
            continue
        threshold = max(3, float(np.median(np.diff(times)))*1.5)
        candidates = []
        for start, end in zip(times, times[1:]):
            local = [t for t in witnesses[eid] if start < t < end]
            if end-start <= threshold or not local:
                continue
            for t in range(start+1, end):
                if min(abs(t-witness) for witness in local) <= 1:
                    candidates.append((t in local, min(t-start, end-t), t))
        if candidates:
            selected = sorted(t for _, _, t in sorted(candidates, reverse=True)[:budget])
            rows.append(dict(entity=eid, frames=selected,
                             landmarks={name: item["station"] for name,item in bend["landmarks"].items()}))
    return rows[:2]


def merge_samples(previous, proposals, requests):
    """Add source frames to the existing axis without replacing its identities or pose keys."""
    requested = {row["entity"]: set(row["frames"]) for row in requests}
    by_entity = {row["entity"]: row for row in proposals if row.get("representation") == "spline"
                 and isinstance(row.get("entity"), str)}
    result = []
    for spec in previous:
        actor = spec.get("entity")
        if spec.get("representation") != "spline" or not isinstance(actor, str) or actor not in requested:
            result.append(spec)
            continue
        earlier = [row for row in spec.get("samples", ()) if isinstance(row, dict)]
        known = {row.get("frame") for row in earlier if type(row.get("frame")) is int}
        names = {row.get("id") for row in spec.get("landmarks", ())
                 if isinstance(row, dict) and isinstance(row.get("id"), str)}
        added = []
        returned = by_entity.get(actor, {}).get("samples")
        for frame in returned if isinstance(returned, list) else ():
            if not isinstance(frame, dict) or type(frame.get("frame")) is not int:
                continue
            t = frame["frame"]
            if t not in requested[actor] or t in known or not isinstance(frame.get("tracks"), dict):
                continue
            named = {name: uv for name, uv in frame["tracks"].items() if name in names}
            if named:
                known.add(t)
                added.append(dict(frame, tracks=named))
        result.append(dict(spec, samples=[*earlier, *added], refill_frames=[row["frame"] for row in added]))
    return result
