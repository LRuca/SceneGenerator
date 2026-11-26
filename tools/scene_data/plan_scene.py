"""Plan a scene from the source clip alone: entities, SAM queries, supports.

The planner sees evenly spaced source frames labeled with geometry-frame
indices and returns the moving entities to segment, the surfaces that carry
them and its reading of the source prompt. Coordinates are not requested here.
"""
import argparse
import io
import json
import re
import time
from pathlib import Path

import numpy as np
from PIL import Image

from scene_baseline.storage import inside, new_run, read_json, reference, write_json
from tools.scene_data.proxy_templates import CATEGORIES
from tools.scene_data.vlm_client import BASE_URL, MODEL, chat_json, image_part, parse_json, text_part, usage

MATERIALS = ("neutral", "wood", "plastic", "metal", "fabric", "fur", "stone")
ROLES = ("primary", "key_prop", "support")
MAX_ENTITIES = 8
PROMPT = """You plan a simplified single-view 3D proxy scene from a short video. You receive the
original text prompt and evenly spaced frames, each labeled with its geometry_frame index.
Describe only what the frames show.

Return one JSON object:
{"analysis": "two or three sentences on what happens and how the camera moves",
 "camera_evidence": "one sentence on camera motion",
 "entities": [{"id": "lowercase_snake_case", "label": "short noun phrase",
               "query": "short noun phrase for an open-vocabulary video segmenter",
               "query_frame": <one of the supplied geometry_frame values>,
               "query_box_xyxy": [left, top, right, bottom] (fractions of that full frame),
               "additional_visible_frames": [<up to two supplied frames where this same entity is clearly visible>],
               "category": "vehicle"|"bicycle_rider"|"person"|"generic",
               "role": "primary"|"key_prop"|"support",
               "material": "neutral"|"wood"|"plastic"|"metal"|"fabric"|"fur"|"stone",
               "proportions": [length, height, depth] (generic only), "upright": true|false (generic only),
               "evidence": "frames and appearance that identify it"}],
 "supports": [{"id": "lowercase_snake_case", "label": "short noun phrase",
               "evidence": "what rests or moves on it"}],
 "structures": [{"id": "lowercase_snake_case", "label": "short noun phrase",
                 "kind": "wall"|"surface"|"object",
                 "proportions": [length, height, depth] (object only; relative sizes, largest 1),
                 "repeat": {"count": 2-12, "part": "cylinder"|"box"} (object only, optional),
                 "material": "neutral"|"wood"|"plastic"|"metal"|"fabric"|"fur"|"stone",
                 "evidence": "frames and why it matters for occlusion or layout"}],
 "actions": [{"id":"stable_lowercase_id","subject":"entity ID","reference":"another entity, structure or support ID, or null",
              "description":"free-text action to preserve","frames":[<supplied geometry_frame>],
              "predicates":["projection"|"depth_order"|"finite_crossing"|"clearance"|"contact"|"order"],
              "predicate_references":{"predicate":"different entity, structure, support ID, or null"},
              "required":true|false,"evidence":"what the source actually shows"}],
 "tool_focus": [{"frames": [<supplied geometry_frame>], "evidence": "brief change in pose, contact, or occlusion that determines the action"}],
 "passages": [{"id": "lowercase_snake_case", "wall": "structure ID",
                "evidence": "visible inner boundary and how it relates to the action",
                "views": [{"frame": <supplied geometry_frame>, "uv": [[x,y],[x,y],[x,y],[x,y]]}],
                "traversal": {"subject": "entity ID", "keys": [{"frame": <supplied geometry_frame>,
                              "distance": <signed depth in estimated opening widths>}],
                              "evidence": "observed approach, crossing, and recession"} or null}],
 "prompt_assessment": [{"quote": "verbatim substring of the original prompt",
                        "status": "supported"|"contradicted"|"unknown", "evidence": "..."}],
 "control_prompt": "one or two sentences describing the visible action and camera for a video generator"}

entities: at most eight people, animals, vehicles or moved objects that matter to the
action, occlusion or composition, most important first, exactly one with role primary.
A person riding a bicycle or motorcycle is one entity with category bicycle_rider.
Cars, vans, trucks and buses are vehicle. Choose query_frame where that entity is
large, sharp and unoccluded. The query must single out that entity by its most
visible appearance and type, using a short noun phrase without action or other
objects. List separately trackable actors and props when their joint motion
matters. Check for brief crossing actors, changes of direction and reappearances
across the full sequence. Use additional_visible_frames for an early appearance
and a later appearance separated from query_frame where this entity is distinctly
visible. In query_box_xyxy, tightly outline this entity alone in query_frame,
using coordinates in [0,1]. Include its full visible extent without any connected
actor or prop. Omit the box if you cannot separate it. Only report frames with
direct visual evidence. Do not list static scenery as an entity.
structures: at most three static background structures that hide part of an entity or
bound the space the entities move in: a wall, fence or shelf row behind the action as
kind wall; a near mound, crest, ledge or slope of the terrain that hides the lower part
of an entity as kind surface; a counter, column, bench, pole or parked object in front of
or beside the action as kind object. When an object is a row of separate thin members with gaps
between them (poles, posts, pillars), give it as one object whose proportions cover
the whole row and add "repeat" with the number of members and their shape. Omit sky, distant scenery and the support ground. Leave the list
empty when no static structure matters.
For category generic give "proportions": [length, height, depth] of the object's
upright bounding box, length its longest horizontal side, and "upright": true when it
keeps a vertical axis while it moves.
supports: the ground surfaces the entities stand or move on, such as a road or a dirt
track, most important first. Entity and support IDs must all differ.
passages: Include a visible opening in a wall when it matters to the action. Mark the
inner corners clockwise from upper left in full-frame coordinates. Give the two
upper corners in at least two supplied views and at least one visible lower corner
across those views. Use null for an occluded lower corner. With clear evidence that a listed entity goes through it, give
at least three ordered depth keys from negative (camera side) through zero (at the
opening) to positive (behind it). Omit traversal if it only walks past the opening.
actions: Nominate the important visible actions freely, including actions for which no
existing tool is obvious. Bind the participant and, when there is one, the specific
reference object. Use several supplied frames covering the action. Use finite_crossing
when movement must go from one side of a bounded opening, obstacle or reference span
to the other; use clearance if the body must clear a solid. Use order when several
visible parts follow one another through the same crossing. Use projection for
a visible change in apparent position, footprint, or facing, as well as entering or leaving
the image or a crop that matters to the action. Use depth_order when one named object
visibly overlaps and lies in front of another. Use contact for actual visible contact.
An action can need multiple conditions, such as contact and a visible change of facing.
Only list conditions that are central to this action and supported in the source.
Use predicate_references if a condition uses a different reference, such as a
landing surface for contact and a barrier for finite_crossing.
An action description is not a tool name.
prompt_assessment: split the original prompt into its claims and judge each one from
the frames. Each quote must be copied verbatim from the original prompt.
Return JSON only.
"""
MAX_STRUCTURES = 3


def proportions(value):
    """Relative [length, height, depth] scaled so the largest is one, or None."""
    if (not isinstance(value, list) or len(value) != 3
            or any(type(v) not in (int, float) or not v > 0 for v in value)):
        return None
    top = max(value)
    return [round(max(float(v) / top, .02), 3) for v in value]


IDENTIFIER = re.compile(r"^[a-z][a-z0-9_]{0,39}$")


def geometry_frames(count):
    """Source-frame index of every geometry frame, as in the VGGT export."""
    return np.unique(np.linspace(0, count - 1, min(49, count)).round().astype(int))


def sample_frames(rgb, views):
    indices = geometry_frames(len(rgb))
    chosen = np.unique(np.linspace(0, len(indices) - 1, min(views, len(indices))).round().astype(int))
    frames = []
    for g in chosen:
        array = np.rint(np.clip(rgb[indices[g]], 0, 1) * 255).astype(np.uint8)
        image = Image.fromarray(array)
        scale = 960 / max(image.size)
        if scale > 1:
            image = image.resize((round(image.width * scale), round(image.height * scale)),
                                 Image.Resampling.LANCZOS)
        frames.append((int(g), int(indices[g]), image))
    return frames, len(indices)


def normalize_passages(rows, walls, entities, offered, used):
    passages = []
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        name, wall = row.get("id"), row.get("wall")
        evidence = row.get("evidence")
        if (not isinstance(name, str) or not IDENTIFIER.fullmatch(name) or name in used
                or wall not in walls or not isinstance(evidence, str) or not evidence.strip()):
            continue
        views = {}
        offered_views = row.get("views")
        for view in offered_views if isinstance(offered_views, list) else []:
            if not isinstance(view, dict) or type(view.get("frame")) is not int or view["frame"] not in offered:
                continue
            points = view.get("uv")
            if (isinstance(points, list) and len(points) == 4 and all(
                    (i >= 2 and p is None) or (isinstance(p, list) and len(p) == 2
                    and all(type(x) in (int, float) and 0 <= x <= 1 for x in p))
                    for i,p in enumerate(points))):
                tl, tr, br, bl = points
                if (tl[0] < tr[0] and (br is None or tr[1] < br[1]) and (bl is None or tl[1] < bl[1])
                        and (br is None or bl is None or bl[0] < br[0])):
                    views[view["frame"]] = points
        if len(views) < 2 or not any(p is not None for points in views.values() for p in points[2:]):
            continue
        item = dict(id=name, wall=wall, evidence=evidence, views=[dict(frame=t, uv=views[t]) for t in sorted(views)])
        traversal = row.get("traversal")
        if isinstance(traversal, dict) and traversal.get("subject") in entities:
            keys = traversal.get("keys")
            if isinstance(keys, list) and all(
                isinstance(k, dict) and type(k.get("frame")) is int and k["frame"] in offered
                and type(k.get("distance")) in (int, float) and -4 <= k["distance"] <= 4 for k in keys
            ) and len(keys) >= 3:
                frames = [k["frame"] for k in keys]
                distances = [k["distance"] for k in keys]
                note = traversal.get("evidence")
                if (frames == sorted(set(frames)) and distances == sorted(distances)
                        and distances[0] < 0 < distances[-1] and 0 in distances
                        and isinstance(note, str) and note.strip()):
                    item["traversal"] = dict(subject=traversal["subject"], keys=keys, evidence=note)
        passages.append(item)
        used.add(name)
    return passages


def normalize(doc, source_prompt, allowed_frames, frame_count):
    """Keep only plan rows that satisfy the downstream contracts."""
    rejected, entities, supports, names = [], [], [], set()
    for row in doc.get("entities", []) if isinstance(doc.get("entities"), list) else []:
        try:
            name, frame = row["id"], row["query_frame"]
            if not isinstance(name, str) or not IDENTIFIER.match(name) or name in names:
                raise ValueError("Entity ID must be a unique lowercase identifier")
            if any(not isinstance(row.get(k), str) or not row[k].strip() for k in ("label", "query")):
                raise ValueError("Entity needs a label and a segmentation query")
            if type(frame) is not int or not 0 <= frame < frame_count:
                raise ValueError("Query frame outside the geometry frames")
            if row.get("category") not in CATEGORIES:
                raise ValueError("Unknown entity category")
            if len(entities) == MAX_ENTITIES:
                raise ValueError("Entity budget exceeded")
            names.add(name)
            item = dict(id=name, label=row["label"].strip(), query=row["query"].strip(),
                        query_frame=frame, category=row["category"],
                        role=row.get("role") if row.get("role") in ROLES else "key_prop",
                        material=row.get("material") if row.get("material") in MATERIALS else "neutral",
                        evidence=str(row.get("evidence", "")).strip())
            box = row.get("query_box_xyxy")
            if (frame in allowed_frames and isinstance(box, list) and len(box) == 4
                    and all(type(v) in (int, float) and 0 <= v <= 1 for v in box)
                    and box[0] < box[2] and box[1] < box[3]):
                item["query_box_xyxy"] = box
            extra = row.get("additional_visible_frames")
            if isinstance(extra, list):
                item["additional_visible_frames"] = list(dict.fromkeys(
                    t for t in extra if type(t) is int and t in allowed_frames and t != frame))[:2]
            if row["category"] == "generic":
                ratio = proportions(row.get("proportions"))
                if ratio:
                    item["proportions"] = ratio
                item["upright"] = row.get("upright") is True
            entities.append(item)
        except (KeyError, TypeError, ValueError) as exc:
            rejected.append(dict(kind="entity", record=row, reason=str(exc)))
    for row in doc.get("supports", []) if isinstance(doc.get("supports"), list) else []:
        try:
            name = row["id"]
            if not isinstance(name, str) or not IDENTIFIER.match(name) or name in names:
                raise ValueError("Support ID must be a unique lowercase identifier")
            if not isinstance(row.get("label"), str) or not row["label"].strip():
                raise ValueError("Support needs a label")
            names.add(name)
            supports.append(dict(id=name, label=row["label"].strip(),
                                 evidence=str(row.get("evidence", "")).strip()))
        except (KeyError, TypeError, ValueError) as exc:
            rejected.append(dict(kind="support", record=row, reason=str(exc)))
    structures = []
    for row in doc.get("structures", []) if isinstance(doc.get("structures"), list) else []:
        try:
            name = row["id"]
            if not isinstance(name, str) or not IDENTIFIER.match(name) or name in names:
                raise ValueError("Structure ID must be a unique lowercase identifier")
            if not isinstance(row.get("label"), str) or not row["label"].strip():
                raise ValueError("Structure needs a label")
            if row.get("kind") not in ("wall", "surface", "object"):
                raise ValueError("Structure kind must be wall, surface or object")
            if len(structures) == MAX_STRUCTURES:
                raise ValueError("Structure budget exceeded")
            names.add(name)
            item = dict(id=name, label=row["label"].strip(), kind=row["kind"],
                        material=row.get("material") if row.get("material") in MATERIALS else "neutral",
                        evidence=str(row.get("evidence", "")).strip() or row["label"].strip())
            if row["kind"] == "object":
                item["proportions"] = proportions(row.get("proportions")) or [1., 1., 1.]
                repeat = row.get("repeat")
                if (isinstance(repeat, dict) and type(repeat.get("count")) is int and 2 <= repeat["count"] <= 12
                        and repeat.get("part") in ("cylinder", "box")):
                    item["repeat"] = dict(count=repeat["count"], part=repeat["part"])
            structures.append(item)
        except (KeyError, TypeError, ValueError) as exc:
            rejected.append(dict(kind="structure", record=row, reason=str(exc)))
    if not entities:
        raise ValueError("Planner returned no usable entity")
    # Exactly one primary entity: the first declared, else the first listed.
    primary = next((e for e in entities if e["role"] == "primary"), entities[0])
    for entity in entities:
        if entity is primary:
            entity["role"] = "primary"
        elif entity["role"] == "primary":
            entity["role"] = "key_prop"
    claims = []
    for row in doc.get("prompt_assessment", []) if isinstance(doc.get("prompt_assessment"), list) else []:
        quote = row.get("quote") if isinstance(row, dict) else None
        if (isinstance(quote, str) and quote and quote in source_prompt and
                row.get("status") in ("supported", "contradicted", "unknown") and row.get("evidence")):
            claims.append(dict(quote=quote, status=row["status"], evidence=str(row["evidence"])))
        else:
            rejected.append(dict(kind="prompt_assessment", record=row,
                                 reason="Quote is not a verbatim substring with status and evidence"))
    if not claims:
        claims = [dict(quote=source_prompt, status="unknown",
                       evidence="The planner returned no verbatim claim; the prompt is left unassessed.")]
    analysis = doc.get("analysis")
    if not isinstance(analysis, str) or not analysis.strip():
        raise ValueError("Planner returned no analysis")
    control = doc.get("control_prompt")
    camera = doc.get("camera_evidence")
    passages = normalize_passages(doc.get("passages"), [s["id"] for s in structures if s["kind"] == "wall"],
                                  [e["id"] for e in entities], allowed_frames, names)
    tool_focus = []
    for item in doc.get("tool_focus", [])[:6] if isinstance(doc.get("tool_focus"), list) else ():
        if not isinstance(item, dict) or not isinstance(item.get("frames"), list) or not isinstance(item.get("evidence"), str):
            continue
        frames = sorted({t for t in item["frames"] if type(t) is int and t in allowed_frames})[:4]
        if frames and item["evidence"].strip():
            tool_focus.append(dict(frames=frames, evidence=item["evidence"].strip()[:400]))
    from tools.scene_data.action_constraints import normalize_actions
    actions = normalize_actions(doc.get("actions"), {e["id"] for e in entities}, names, allowed_frames)
    return dict(analysis=analysis.strip(), entities=entities, supports=supports, structures=structures, actions=actions,
                passages=passages, tool_focus=tool_focus, prompt_assessment=claims,
                camera_evidence=camera.strip() if isinstance(camera, str) and camera.strip() else analysis.strip(),
                control_prompt=control.strip() if isinstance(control, str) and control.strip() else source_prompt,
                query_frames_offered=allowed_frames, rejected=rejected)


# Short category nouns retried by the segmenter only when the planned query finds nothing.
GENERIC_QUERIES = {"vehicle": "car", "bicycle_rider": "bicycle and rider", "person": "person"}


def fallback_queries(entity):
    rows = [entity["label"], GENERIC_QUERIES.get(entity["category"])]
    return [q for q in dict.fromkeys(rows) if q and q != entity["query"]]


def observations(plan):
    return [dict(id=e["id"], label=e["label"], query=e["query"], query_frame=e["query_frame"],
                 fallback_queries=fallback_queries(e), additional_visible_frames=e.get("additional_visible_frames", []),
                 **{k: e[k] for k in ("query_box_xyxy", "previous_observation", "recovery_seeds") if k in e},
                 role="actor" if e["role"] == "primary" else "prop", motion="rigid_dynamic", kind="box")
            for e in plan["entities"]]


REPRESENTATION = dict(person="two_hinge_human")


def build_recipe(plan, metadata, keep=None, appearance=(), representation=None):
    """Semantic recipe; `keep` limits modeled entities without changing the parser request.
    `representation` overrides the per-category default for individual entities."""
    representation = representation or {}
    duration = int(np.clip(round(metadata["frames"] / metadata["fps"]), 4, 15))
    modeled = [e for e in plan["entities"] if keep is None or e["id"] in keep]
    return dict(schema="scene_data.recipe.v1", id=metadata["case"], seed=metadata["seed"],
                source_model=metadata["model"], source_duration_s=duration,
                source_prompt=metadata["prompt"], source_family=metadata.get("film", "imported source"),
                expected_action="source_observed_motion", downstream_prompt=plan["control_prompt"],
                scene_plan=dict(entities=[dict(id=e["id"], label=e["label"], observation=e["id"],
                                               representation=representation.get(e["id"], REPRESENTATION.get(e["category"], "box")),
                                               motion="rigid",
                                               semantic_style=dict(role=e["role"], material=e["material"]))
                                          for e in modeled], relations=[]),
                observations=observations(plan),
                appearance=[dict(entity=name, role="appearance_only", largest_component=True)
                            for name in appearance])


def jpeg(image):
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=92)
    return buffer.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--views", type=int, default=12)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--base-url", default=BASE_URL)
    parser.add_argument("--timeout", default=180, type=float)
    args = parser.parse_args()
    start = time.perf_counter()
    source = inside(args.source_run)
    metadata = read_json(source / "run.json")
    rgb = np.load(inside(source / "rgb.npy"), mmap_mode="r")
    if len(rgb) != metadata["frames"]:
        raise ValueError("Source frames differ from their metadata")
    out = new_run(args.out)
    (out / "images").mkdir()
    frames, frame_count = sample_frames(rgb, args.views)
    parts = [text_part(dict(original_prompt=metadata["prompt"], fps=metadata["fps"],
                            geometry_frame_count=frame_count))]
    images = {}
    for g, src, image in frames:
        path = out / "images" / f"g{g:03d}.jpg"
        path.write_bytes(jpeg(image))
        images[f"g{g:03d}"] = dict(geometry_frame=g, source_frame=src, image=reference(path))
        parts += [text_part(dict(image_id=f"g{g:03d}", geometry_frame=g, time_s=src / metadata["fps"])),
                  image_part(path)]
    write_json(out / "input.json", dict(schema="scene_data.plan_input.v1", source=reference(source / "rgb.npy"),
                                        source_metadata=reference(source / "run.json"), images=images,
                                        instruction=PROMPT, requested_model=args.model,
                                        producer=reference(__file__)))
    prepared = time.perf_counter()
    raw, doc = chat_json(PROMPT, parts, model=args.model, base_url=args.base_url, timeout=args.timeout)
    received = time.perf_counter()
    write_json(out / "response.json", raw)
    plan = normalize(doc, metadata["prompt"], [g for g, _, _ in frames], frame_count)
    plan.update(schema="scene_data.scene_plan.v1", input=reference(out / "input.json"),
                response=reference(out / "response.json"), model=raw.get("model"), origin="vlm",
                usage=usage(raw), timing_s=dict(prepare=prepared - start, completion=received - prepared))
    write_json(out / "plan.json", plan)
    write_json(out / "recipe.json", build_recipe(plan, metadata))
    print(out / "plan.json")


if __name__ == "__main__":
    main()
