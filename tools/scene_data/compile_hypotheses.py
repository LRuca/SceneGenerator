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
from tools.scene_data.proxy_templates import TEMPLATES, contact_part, landmark_local

REVIEWER = "scene_data.compile_hypotheses from VLM observations"
KEY_STEP = 4
MAX_GAP = 2
PHASE_PAD = 3
MIN_AREA = 12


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


def near_signs(rows, n):
    """+1 when the near flank is the vehicle's +z (left) side, from front/rear hub order in the image."""
    by_frame = defaultdict(dict)
    for row in rows:
        if row["kind"] == "landmark" and "geometry_point" in row:
            by_frame[row["geometry_frame"]][row["part_id"]] = row["geometry_point"][0]
    measured = {}
    for frame, parts in by_frame.items():
        for side in ("near", "far"):
            front, rear = parts.get(f"front_hub_{side}"), parts.get(f"rear_hub_{side}")
            if front is not None and rear is not None and abs(front - rear) > 2:
                measured[frame] = 1 if front < rear else -1
                break
    if not measured:
        return {}, measured
    frames = np.array(sorted(measured))
    signs = {}
    for t in range(n):
        nearest = int(frames[np.abs(frames - t).argmin()])
        signs[t] = measured[nearest]
    return signs, measured


def inside_box(point, mask_box, h, w, pad=.1):
    x0, y0, x1, y1 = mask_box
    u, v = center_uv(point, h, w)
    dx, dy = (x1 - x0) * pad, (y1 - y0) * pad
    return x0 - dx <= u <= x1 + dx and y0 - dy <= v <= y1 + dy


def rigid_pose(entity, category, rows, masks, seen, shown, h, w, report):
    template = TEMPLATES[category]
    signs, measured = near_signs(rows, len(shown)) if template["sided_landmarks"] else ({}, {})
    report["near_sign_measured"] = {str(k): v for k, v in sorted(measured.items())}
    points, dropped = defaultdict(dict), []
    for row in rows:
        if row["kind"] != "landmark" or "geometry_point" not in row:
            continue
        t = row["geometry_frame"]
        local = landmark_local(category, row["part_id"], signs.get(t))
        reason = None
        if local is None:
            reason = "not a template landmark or side unresolved"
        elif not seen[t] or not shown[t]:
            reason = "frame without a visible mask"
        elif not inside_box(row["geometry_point"], edges_box(masks[t], h, w), h, w):
            reason = "point outside the confirmed mask box"
        uv = center_uv(row["geometry_point"], h, w)
        if reason is None and not all(0 <= c <= 1 for c in uv):
            reason = "outside the image"
        if reason is None and tuple(local) in points[t]:
            reason = "duplicate local point"
        if reason:
            dropped.append(dict(frame=t, part_id=row["part_id"], reason=reason))
            continue
        points[t][tuple(local)] = dict(local=local, uv=uv, part=row["part_id"])
    keys = []
    for t in sorted(points):
        chosen = list(points[t].values())
        local = np.array([p["local"] for p in chosen], float)
        if len(chosen) < 4 or np.linalg.matrix_rank(local - local.mean(0)) < 2:
            dropped.append(dict(frame=t, part_id="*", reason=f"only {len(chosen)} usable or collinear points"))
            continue
        keys.append(dict(frame=int(t), points=[dict(local=p["local"], uv=p["uv"]) for p in chosen],
                         evidence="VLM landmarks " + ", ".join(p["part"] for p in chosen)
                                  + f" on geometry frame {t} inside the confirmed {entity} mask."))
    report["rigid_keys"] = [k["frame"] for k in keys]
    report["dropped_landmarks"] = dropped
    if not keys:
        return None, signs
    pose = dict(front_axis=template["front_axis"], size_ratio=list(template["size_ratio"]),
                size_evidence=template["size_evidence"], keys=keys,
                parts=[dict(id=p["id"], center=list(p["center"]), size=list(p["size"])) for p in template["parts"]])
    return pose, signs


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
        layout.append(dict(id=surface, role="ground", surface_model="terrain", semantic_role="support",
                           fit_boundary=False, material="neutral",
                           evidence=evidence.get(surface) or f"VLM support polygons of {surface}.",
                           regions=[dict(frame=t, polygon=frames[t][1]) for t in sorted(frames)]))
    return layout


def contact_frames(category, rows, signs):
    found = defaultdict(set)
    for row in rows:
        if row["kind"] == "contact" and row["visibility"] != "unknown":
            t = row["geometry_frame"]
            part = contact_part(category, row["part_id"], signs.get(t))
            if part:
                found[part].add((int(t), row.get("related_surface")))
    return found


def relations_for(entity, category, rows, signs, shown, surfaces, n_geometry, keyframes):
    contacts = contact_frames(category, rows, signs)
    mentioned = [s for frames in contacts.values() for _, s in frames if s in surfaces]
    terrain = max(set(mentioned), key=mentioned.count) if mentioned else surfaces[0]

    def relation(part, basis, frames, start, end):
        return dict(kind="supported_by", basis=basis, subject=entity, subject_part=part, object=terrain,
                    object_part="surface", subject_anchor=[0, -.5, 0], evidence_frames=frames,
                    evidence=(f"VLM marks the {part} tire touching {terrain} on frames {frames}."
                              if basis == "observed" else
                              f"A grounded {category} keeps its {part} wheel on {terrain} while visible."))

    phases = []
    if TEMPLATES[category]["grounded"]:
        parts = [p["id"] for p in TEMPLATES[category]["parts"] if p["id"] != "body"]
        for start, end in spans(shown):
            rels = []
            for part in parts:
                frames = sorted({t for t, _ in contacts.get(part, ()) if start <= t <= end})
                inferred = [t for t in keyframes if start <= t <= end] or [start]
                rels.append(relation(part, "observed" if frames else "inferred", frames or inferred, start, end))
            phases.append(dict(frames=[start, end], relations=rels,
                               evidence=f"{entity} is visible and rolling on {terrain} over frames {start}-{end}."))
    else:
        frames = sorted({t for values in contacts.values() for t, _ in values})
        clusters = []
        for t in frames:
            if clusters and t - clusters[-1][-1] <= 2 * PHASE_PAD:
                clusters[-1].append(t)
            else:
                clusters.append([t])
        for cluster in clusters:
            start, end = max(0, cluster[0] - PHASE_PAD), min(n_geometry - 1, cluster[-1] + PHASE_PAD)
            rels = [relation(part, "observed", sorted({t for t, _ in values if start <= t <= end}), start, end)
                    for part, values in sorted(contacts.items())
                    if any(start <= t <= end for t, _ in values)]
            phases.append(dict(frames=[start, end], relations=rels,
                               evidence=f"Observed tire contact of {entity} with {terrain} near frames {cluster}."))
    return phases, terrain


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


def merge_candidates(run, entity, candidates, masks, geometry, out):
    folder = out / "merged" / entity
    folder.mkdir(parents=True, exist_ok=False)
    merged_id = f"{entity}:merged"
    np.savez_compressed(folder / "masks.npz", masks=masks[None], ids=np.array([merged_id]))
    sources = sorted({owner_of(run, entity, c) for c in candidates})
    write_json(folder / "manifest.json", dict(
        schema="scene_data.merged_observation.v1", entity=entity, candidates=candidates,
        sources=[reference(run / "sam" / s / "manifest.json") for s in sources],
        geometry_manifest=geometry, data=reference(folder / "masks.npz"),
        visibility=masks.any(axis=(1, 2)).tolist(), operation="union"))
    return dict(manifest=reference(folder / "manifest.json"), data=reference(folder / "masks.npz"),
                candidate=merged_id)


def compile_run(run, annotations_path, plan_path, recipe_path, out):
    annotations, plan, recipe = read_json(annotations_path), read_json(plan_path), read_json(recipe_path)
    metadata = read_json(run / "run.json")
    geometry_path = run / "geometry/manifest.json"
    geometry = reference(geometry_path)
    manifest, bundle = load_bundle(geometry["path"])
    n, h, w = bundle["depth"].shape
    rgb = np.load(verify(manifest["source_rgb"]), mmap_mode="r")
    video = run / "rgb.mp4"
    modeled = [e["id"] for e in recipe["scene_plan"]["entities"]]
    categories = {e["id"]: e.get("category", "generic") for e in plan["entities"]}
    selections = {row["entity_id"]: row.get("candidate_ids") or [row["candidate_id"]]
                  for row in annotations["selections"] if row.get("candidate_id") is not None}
    rows = defaultdict(list)
    for row in annotations["observations"]:
        rows[row["entity_id"]].append(row)
    report = dict(entities={}, skipped={})
    spatial, rigid, signs_by, bound = [], {}, {}, {}
    for entity in modeled:
        if entity not in selections:
            report["skipped"][entity] = "no confirmed SAM candidate"
            continue
        masks = selected_masks(run, entity, selections[entity], (n, h, w))
        if len(selections[entity]) > 1:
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
        if intervals:
            item["unseen_intervals"] = intervals
        category = categories.get(entity)
        if category in TEMPLATES:
            pose, signs = rigid_pose(entity, category, rows[entity], masks, seen, shown, h, w, entity_report)
            signs_by[entity] = signs
            if pose:
                item["rigid_pose"] = pose
                rigid[entity] = (category, shown, frames)
        entity_report.update(keyframes=frames, unseen=[i["frames"] for i in intervals])
        report["entities"][entity] = entity_report
        spatial.append(item)
    if not spatial:
        raise ValueError("No modeled entity has a confirmed visible SAM candidate")
    common = dict(geometry=geometry, reviewer=REVIEWER, analysis=plan["analysis"],
                  coordinate_space="normalized_image_edges", image_hw=[int(h), int(w)])
    out = new_run(out)
    bound = {e: merge_candidates(run, e, selections[e], masks, geometry, out) for e, masks in bound.items()}
    written = {}
    spatial_doc = dict(schema="scene_baseline.spatial_hypotheses.v1", source_video_sha256=sha256(video),
                       entities=spatial, **common)
    from scene_baseline.temporal_occupancy import validate as validate_spatial
    validate_spatial(spatial_doc, geometry, (n, h, w), modeled)
    write_json(out / "spatial_hypotheses.json", spatial_doc)
    written["spatial"] = "spatial_hypotheses.json"
    all_rows = [r for values in rows.values() for r in values]
    layout = support_layout(all_rows, plan, set(modeled), h, w)
    if layout:
        structure = dict(schema="scene_baseline.structure_hypotheses.v1", source_video=reference(video),
                         camera=dict(mode="estimated", evidence=plan["camera_evidence"]),
                         layout=layout, shapes=[], **common)
        from scene_baseline.structure_refinement import validate as validate_structure
        validate_structure(structure, geometry, video, (n, h, w), modeled)
        write_json(out / "structure_hypotheses.json", structure)
        written["structure"] = "structure_hypotheses.json"
    surfaces = [p["id"] for p in layout]
    phases, terrains = [], set()
    if surfaces:
        for entity, (category, shown, frames) in rigid.items():
            entity_phases, terrain = relations_for(entity, category, rows[entity], signs_by[entity], shown,
                                                   surfaces, n, frames)
            entity_phases = [p for p in entity_phases if p["relations"]]
            if entity_phases:
                phases += entity_phases
                terrains.add(terrain)
    if phases:
        claims = [c for c in plan["prompt_assessment"] if c.get("quote") and c["quote"] in recipe["source_prompt"]]
        if not claims:
            claims = [dict(quote=recipe["source_prompt"], status="unknown",
                           evidence="No verbatim planner claim survived; the prompt is left unassessed.")]
        members = [dict(entity=e, adjust=["root", "tilt"]) for e in rigid]
        members += [dict(entity=t, adjust=[]) for t in sorted(terrains)]
        interaction = dict(schema="scene_baseline.interaction_hypotheses.v1", recipe=reference(recipe_path),
                           source_video=reference(video), geometry=geometry, reviewer=REVIEWER,
                           analysis=plan["analysis"], prompt_assessment=claims,
                           groups=[dict(id="whole_scene", members=members, phases=phases,
                                        evidence="Rigid proxies follow their observed support surfaces.")])
        from scene_baseline.interaction_refinement import validate as validate_interaction
        validate_interaction(interaction, recipe_path, video, geometry_path, set(modeled) | set(surfaces),
                             metadata["frames"], (), ())
        write_json(out / "interaction_hypotheses.json", interaction)
        written["interaction"] = "interaction_hypotheses.json"
    write_json(out / "candidate_selection.json",
               dict(schema="scene_data.candidate_selection.v1",
                    selections={e: bound.get(e, selections[e][0]) for e in modeled if e in selections},
                    annotations=reference(annotations_path)))
    written["candidate_selection"] = "candidate_selection.json"
    report.update(schema="scene_data.compile_report.v1", written=written, layout=surfaces,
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
    args = parser.parse_args()
    start = time.perf_counter()
    out, report = compile_run(inside(args.source_run), inside(args.annotations), inside(args.plan),
                              inside(args.recipe), args.out)
    report["timing_s"] = time.perf_counter() - start
    write_json(out / "report.json", report)
    print(out / "report.json")


if __name__ == "__main__":
    main()
