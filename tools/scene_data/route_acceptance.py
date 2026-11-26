"""Evaluate independently witnessed route events on the actual rendered scene."""
from collections import defaultdict

from scene_baseline.source_visibility_constraints import source_occlusion_counts
from scene_baseline.storage import read_json, reference


def assessment(events):
    required, local, timing = [], [], defaultdict(list)
    crossings = []
    named_local = {}
    for row in events:
        event = row["event"]
        if row["kind"] == "occludes" and event.get("enforce_local_order"):
            for frame in row["frames"]:
                key = tuple(event.get(name) for name in ("subject","object","subject_part","object_part",
                                                         "subject_landmark","object_landmark"))
                overlap, front = source_occlusion_counts(frame)
                named_local[(*key, frame["frame"])] = overlap > 0 and front * 2 >= overlap
    for row in events:
        event = row["event"]
        if row["kind"] == "passage" and any(c["location"].get("witness_strength") for c in row["crossings"]):
            for sample in row.get("solid_sweep", ()):
                if sample["penetration"] > .025:
                    required.append(dict(entity=event["subject"], obstacle=event["object"],
                                         part=event["object_part"], frame=sample["frames"][0],
                                         frames=sample["frames"], reason="solid_sweep_penetration"))
            for crossing in row["crossings"]:
                loc = crossing["location"]
                if not loc.get("witness_strength"):
                    continue
                hits = [h for h in crossing["hits"] if h["side_matches"] is True]
                clear = [h for h in hits if h.get("clearance_radii", 0.) >= -.05]
                frame = loc.get("witness_frame", sum(loc["frames"])//2)
                item = dict(entity=event["subject"], obstacle=event["object"], part=event["object_part"],
                            landmark=loc["landmark"], frame=frame, side=event["side"], frames=loc["frames"])
                if loc.get("side_only"):
                    actor, obstacle, member, name = event["subject"],event["object"],event["object_part"],loc["landmark"]
                    key = ((actor,obstacle,loc["part"],member,name,None,frame) if event["side"] == "near"
                           else (obstacle,actor,member,loc["part"],None,name,frame))
                    reason = ("wrong_or_unknown_side_at_witness" if crossing.get("side_at_witness") is not True
                              else "source_occlusion_not_reproduced" if named_local.get(key) is False else None)
                    if reason:
                        failure = dict(item, reason=reason)
                        crossings.append(failure)
                        if loc["witness_strength"] >= 2:
                            required.append(failure)
                    continue
                if not hits or not clear:
                    failure = dict(item, reason="missed_crossing" if not hits else "insufficient_clearance")
                    crossings.append(failure)
                    if loc["witness_strength"] >= 2:
                        required.append(failure)
                if clear:
                    key = event["subject"], event["object"], event["axis"], loc["landmark"]
                    timing[key].append((row.get("gate_position", 0.), clear[0]["frame"], item, loc["witness_strength"]))
        if row["kind"] == "continuous_crop":
            missed = [frame["frame"] for frame in row["frames"] if not frame["matches"]]
            if missed:
                required.append(dict(entity=row["entity"],frame=missed[0],frames=missed,
                                     side=event["side"],stage="visibility",
                                     reason="continuous_crop_not_reproduced"))
        if row["kind"] == "occludes" and event.get("enforce_local_order"):
            for frame in row["frames"]:
                overlap, front = source_occlusion_counts(frame)
                if not overlap or front * 2 < overlap:
                    local.append(dict(entity=event["subject"], obstacle=event["object"], frame=frame["frame"]))
    for entries in timing.values():
        entries.sort(key=lambda row: row[0])
        for before, after in zip(entries, entries[1:]):
            if after[0] > before[0] and after[1] <= before[1]:
                failure = dict(after[2], reason="out_of_order")
                crossings.append(failure)
                if min(before[3], after[3]) >= 2:
                    required.append(failure)
    return dict(status="event_failed" if required else "no_failed_required_event",
                required_failures=required, crossing_failures=crossings, local_failures=local)


def compare_candidates(candidates, groups, spatial, *, finite_report=None):
    """Keep required events as the acceptance criterion for each candidate."""
    from scene_baseline.event_review import review

    from tools.scene_data.action_constraints import verify_actions

    ledger = spatial.get("action_ledger", [])
    scores = {}
    for name, path in candidates.items():
        audit = path.parent / "selection_events.json"
        review(path, groups, spatial, audit, measure_occupancy=True)
        report = read_json(audit)
        result = assessment(report["events"])
        actions = verify_actions(ledger, report["events"], finite_report or {})
        required_actions = {row["id"]: row["status"] for row in actions if row["required"]}
        metrics = [len(result[key]) for key in ("required_failures", "crossing_failures", "local_failures")]
        scores[name] = dict(result, required_actions=required_actions, ranking=metrics,
                            source_occupancy_iou=report["source_occupancy_iou"])
        if path.is_file():
            scores[name]["scene"] = reference(path)
    eligible = [name for name, score in scores.items() if not score["required_failures"]
                and all(status == "verified" for status in score["required_actions"].values())]
    if eligible:
        return min(eligible, key=lambda name: scores[name]["ranking"]), scores
    # Retain complete source actions in the diagnostic even when no route
    # qualifies for acceptance. Compare occupancy on the same observed actors.
    common = set.intersection(*(set(score["source_occupancy_iou"]) for score in scores.values()))
    def diagnostic_rank(name):
        score = scores[name]
        verified = sum(status == "verified" for status in score["required_actions"].values())
        occupancy = sum(score["source_occupancy_iou"][eid] for eid in sorted(common))
        return -verified, -occupancy, score["ranking"]
    chosen = min(scores, key=diagnostic_rank)
    return chosen, scores
