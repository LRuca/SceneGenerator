"""Request source-bound point prompts when the automatic masks miss a visible anchor."""
import argparse
import copy
from pathlib import Path

import numpy as np
from PIL import Image

from scene_baseline.contracts import load_bundle
from scene_baseline.storage import inside, new_run, read_json, reference, verify, write_json
from tools.scene_data.plan_scene import jpeg
from tools.scene_data.vlm_client import chat_json, image_part, text_part, usage

PROMPT = """You inspect the original full frames to recover missing video segmentation.
The candidate entity IDs and missing anchor frames are supplied. For each missing target,
locate it in one or two supplied frames where it is clearly visible. Return a JSON object
with a 'seeds' list. Each seed has entity_id, frame, points, point_labels, and evidence.
Use a few precise points on the target alone, in full-image coordinates from 0 to 1.
Point labels are 1 for target and 0 for a neighboring distractor. Thin objects need
positive points along visible material. Never put points across a gap in a thin object.
Omit a seed if the target or its identity cannot be established in that frame."""
MIN_AREA = 12
MAX_VIEWS = 16


def observation_targets(plan, run):
    report = read_json(run / "sam/summary.json")
    geometry = reference(run / "geometry/manifest.json")
    checks = {row["entity"]: row for row in report["entities"]}
    targets = {}
    for entity in plan["entities"]:
        eid = entity["id"]
        row = checks[eid]
        if row["geometry_manifest"] != geometry:
            raise ValueError("Mask recovery requires the current automatic run's geometry")
        issue = row.get("evidence_issue", {}).get("issue")
        if row.get("status") == "blocked_observation_evidence" and issue != "unresolved_cross_query_identity":
            continue
        with np.load(verify(row["data"]), allow_pickle=False) as archive:
            masks = archive["masks"]
            covered = (masks.sum(axis=(2, 3)) >= MIN_AREA).any(axis=0)
        expected = [entity["query_frame"], *entity.get("additional_visible_frames", ())]
        missing = [t for t in dict.fromkeys(expected)
                   if issue == "unresolved_cross_query_identity" or not covered[t]]
        if missing:
            targets[eid] = dict(label=entity["label"], missing=missing,
                                frames_with_mask=np.flatnonzero(covered).tolist(),
                                identity_conflict=issue == "unresolved_cross_query_identity")
    return targets


def normalize_seeds(doc, targets, frames):
    seeds = {}
    rows = doc.get("seeds")
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        eid, frame = row.get("entity_id"), row.get("frame")
        if not isinstance(eid, str) or eid not in targets or type(frame) is not int or frame not in frames:
            continue
        points, labels, evidence = (row.get(k) for k in ("points", "point_labels", "evidence"))
        if (not isinstance(points, list) or not isinstance(labels, list) or not 1 <= len(points) == len(labels) <= 8
                or any(not isinstance(p, list) or len(p) != 2
                       or any(type(x) not in (int, float) or not 0 <= x <= 1 for x in p) for p in points)
                or any(type(x) is not int or x not in (0, 1) for x in labels) or 1 not in labels
                or not isinstance(evidence, str) or not evidence.strip()):
            continue
        choices = seeds.setdefault(eid, {})
        if len(choices) < 2:
            choices.setdefault(frame, dict(frame=frame, points=points, point_labels=labels, evidence=evidence))
    return {eid: list(choices.values()) for eid, choices in seeds.items()}


def recover(plan_path, run, out, review=None):
    plan = read_json(plan_path)
    targets = observation_targets(plan, run)
    manifest, bundle = load_bundle(run / "geometry/manifest.json")
    n = len(bundle["frame_indices"])
    if review:
        from tools.scene_data.tool_dispatch import normalize_failure
        decision = read_json(review)
        packet = read_json(verify(decision["packet"]))
        if packet["evidence"]["source_video"] != reference(run / "rgb.mp4"):
            raise ValueError("Observation repair must come from a review of the current source")
        failure = normalize_failure(decision.get("failure"), n)
        entity = next((e for e in plan["entities"] if failure and e["id"] == failure["entity"]), None)
        if not entity or failure["stage"] not in ("observation", "visibility"):
            return
        eid = entity["id"]
        targets = {eid: dict(label=entity["label"], missing=failure["frames"], reason=failure["evidence"])}
    if not targets:
        return
    rgb = np.load(verify(manifest["source_rgb"]), mmap_mode="r")
    anchors = list(dict.fromkeys(t for row in targets.values() for t in row["missing"]))
    frames = list(dict.fromkeys([*anchors, *(t + d for t in anchors for d in (-2, 2) if 0 <= t + d < n)]))
    frames = sorted(frames[:MAX_VIEWS])
    images = out / "images"
    images.mkdir()
    parts = [text_part(dict(targets=targets))]
    image_refs = {}
    for t in frames:
        source = int(bundle["frame_indices"][t])
        array = np.rint(np.clip(rgb[source], 0, 1) * 255).astype(np.uint8)
        image = Image.fromarray(array)
        image.thumbnail((960, 960), Image.Resampling.LANCZOS)
        path = images / f"g{t:03d}.jpg"
        path.write_bytes(jpeg(image))
        image_refs[str(t)] = reference(path)
        parts += [text_part(dict(frame=t, source_frame=source)), image_part(path)]
    write_json(out / "input.json", dict(source=reference(run / "run.json"), images=image_refs,
                                         observations=reference(run / "sam/summary.json"), targets=targets,
                                         instruction=PROMPT, initial_plan=reference(plan_path),
                                         review=reference(review) if review else None))
    raw, doc = chat_json(PROMPT, parts)
    write_json(out / "response.json", raw)
    seeds = normalize_seeds(doc, targets, frames)
    binding = reference(out / "input.json")
    write_json(out / "decision.json", dict(usage=usage(raw), input=binding, seeds=seeds,
                                            response=reference(out / "response.json")))
    if seeds:
        plan = copy.deepcopy(plan)
        for entity in plan["entities"]:
            eid = entity["id"]
            entity.pop("recovery_seeds", None)
            entity["previous_observation"] = reference(run / "sam" / eid / "manifest.json")
            if eid in seeds:
                entity["recovery_seeds"] = seeds[eid]
        plan["observation_recovery"] = reference(out / "decision.json")
        write_json(out / "plan.json", plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--review", type=Path)
    args = parser.parse_args()
    recover(inside(args.plan), inside(args.source_run), new_run(args.out), inside(args.review) if args.review else None)


if __name__ == "__main__":
    main()
