"""Measure source-anchored events against the final scene, before visual review."""
import argparse
from pathlib import Path

import numpy as np

from scene_baseline.scene import load_scene
from scene_baseline.source_visibility_constraints import source_occlusion_counts
from scene_baseline.storage import inside, read_json, reference, verify, write_json
from tools.scene_data.proxy_templates import landmark_local


def projected_axis_length(source, predicted):
    target = np.subtract(*source)
    measured = np.subtract(*predicted)
    norm = np.linalg.norm(target)
    if norm < 1e-6:
        return None
    # Signed projection along the observed image axis. Reversal and foreshortening
    # can both change the motion while leaving the whole silhouette IoU high.
    along = float(measured @ target / norm**2)
    relative_error = float(np.linalg.norm(measured - target) / norm)
    return dict(along=round(along, 3), relative_error=round(relative_error, 3))


def axes_at_render(scene, bundle, axes, plan, spatial):
    config = {r["id"]: r for r in plan["entities"]}
    specs = {r["id"]: r.get("rigid_pose", {}) for r in spatial}
    entities = {r["id"]: r for r in scene["entities"]}
    _, h, w = bundle["depth"].shape
    results = []
    for row in axes:
        eid, t = row["entity_id"], row["geometry_frame"]
        item, pose = entities.get(eid), specs.get(eid, {})
        if not item or not pose.get("parts") or item["motion"] != "rigid" or not item["renderable"][t]:
            continue
        entity = config[eid]
        # Convert shared template-local shape units to fitted metric dimensions.
        parts = {p["id"]: p for p in item["parts"]}
        first = pose["parts"][0]
        if first["id"] not in parts:
            continue
        dimensions = np.linalg.norm(np.asarray(parts[first["id"]]["canonical_to_entity"])[:3, :3], axis=0)
        dimensions /= first["size"]
        near = None
        for sign in (1, -1):
            local = [landmark_local(entity["category"], name, sign, entity) for name in row["parts"]]
            candidates = [point["local"] for key in pose["keys"] if key["frame"] == t for point in key["points"]]
            if all(point is not None for point in local):
                if near is None:
                    near = local
                if all(list(point) in candidates for point in local):
                    near = local
                    break
        if near is None:
            continue
        camera = np.linalg.inv(bundle["c2w"][t]) @ np.asarray(item["entity_to_world"][t])
        local = np.c_[np.asarray(near) * dimensions, np.ones(2)]
        pixels = local @ camera[:3].T @ bundle["K"][t].T
        if np.any(pixels[:, 2] <= 0):
            continue
        projected = pixels[:, :2] / pixels[:, 2:]
        expected = np.asarray(row["points"]) * [w, h] - .5
        measure = projected_axis_length(expected, projected)
        if measure:
            results.append(dict(entity=eid, frame=t, parts=row["parts"],
                                status="inspect" if measure["relative_error"] > .5 else "aligned",
                                **measure, source=expected.round(2).tolist(), proxy=projected.round(2).tolist()))
    return results


def check(model, compiled, plan_path, out):
    report = read_json(compiled / "report.json").get("tool_dispatch", {})
    path = model / "final_events.json"
    events = read_json(path).get("events", []) if path.is_file() else []
    axes = []
    plan = read_json(plan_path)
    scene_path = model / "fit/scene.json"
    spatial = compiled / "spatial_hypotheses.json"
    if report.get("axes") and scene_path.is_file() and spatial.is_file():
        scene, _, bundle = load_scene(scene_path)
        axes = axes_at_render(scene, bundle, report["axes"], plan, read_json(spatial)["entities"])
    local = []
    for event in events:
        rel = event.get("event", {})
        if event["kind"] == "passage":
            for crossing in event["crossings"]:
                if not any(hit.get("side_matches") is not False for hit in crossing["hits"]):
                    start, end = crossing["location"]["frames"]
                    local.append(dict(stage="interaction", frame=(start+end)//2, subject=rel["subject"],
                                      object=rel["object"], part=rel["object_part"], reason="side_or_window"))
        if event["kind"] == "continuous_crop":
            local += [dict(stage="visibility", frame=row["frame"], subject=event["entity"],
                           side=rel["side"], reason="continuous_crop_not_reproduced")
                      for row in event["frames"] if not row["matches"]]
        if event["kind"] == "occludes" and rel.get("basis") == "observed":
            # Missing overlap and incorrect ordering require different repairs.
            for row in event["frames"]:
                if row["frame"] not in rel.get("evidence_frames", ()):
                    continue
                overlap, front = source_occlusion_counts(row)
                stage = "structure" if not overlap else "interaction" if front * 2 < overlap else None
                if stage:
                    local.append(dict(stage=stage, frame=row["frame"], subject=rel["subject"], object=rel["object"],
                                      part=rel.get("subject_part"), projected_overlap=overlap, visible_front=front,
                                      occluders=row.get("source_region_occluders", {})))
    packet = read_json(model / "agent_review_packet.json")
    frame_count = read_json(verify(packet["evidence"]["geometry_manifest"]))["frames"]
    write_json(out, dict(schema="scene_data.dispatched_event_review.v1",
                         scene=reference(scene_path) if scene_path.is_file() else None,
                         axes=axes, inspect=local, unresolved=report.get("unresolved", {}),
                         entities=[r["id"] for r in plan["entities"] + plan.get("structures", [])],
                         frames=frame_count,
                         source_events=reference(path) if path.is_file() else None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "compiled", "plan", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    check(*(inside(getattr(args, field)) for field in ("model", "compiled", "plan", "out")))


if __name__ == "__main__":
    main()
