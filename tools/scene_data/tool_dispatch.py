"""Choose existing scene tools and collect their inputs from source frames."""
import argparse
import re
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from scene_baseline.contracts import load_bundle
from scene_baseline.source_visibility_constraints import source_occlusion_counts
from scene_baseline.storage import inside, new_run, read_json, reference, verify, write_json
from tools.scene_data.plan_scene import jpeg
from tools.scene_data.vlm_client import chat_json, image_part, text_part, usage

STAGES = ("observation", "landmarks", "representation", "structure", "interaction", "visibility")
MAX_VIEWS = 16
PROMPT = """Select existing geometry tools for a coarse white model of these source frames.
Return one JSON object with arrays representations, occlusions, axes, wall_regions,
supports, part_supports, image_tracks, facing_tracks, member_ends, finite_observations, opening_observations.
Use only supplied entity IDs, geometry frame numbers and source images. Every row
needs an evidence string explaining what is actually visible. Positions are [x,y]
fractions of the full source image, not a crop. Do not use guessed hidden positions.

representations rows:
- {entity, representation:"spline", evidence, section_width, samples:[
  {frame, axis:[[x,y],...], visible_span:[start,end], tracks:{landmark_id:[x,y]}}],
  landmarks:[{id,station,span:[start,end]}], plane:"ground"|"view"} when the object's lengthwise
  body bends and the bend matters to the event. Trace 4–8 distinct ordered points
  along its visible centerline, consistently from the same physical end. Give a
  visible cross-section width as a fraction of image width, measured across the torso
  perpendicular to the axis. When both dimensions have visible support, include
  section_ratio:[vertical thickness,horizontal thickness] (relative, max 4) and
  section_evidence explaining the source views and the distinct dimensions. Use plane ground
  when the main body follows a planar support. Trace the main body axis; keep
  independently moving ends and appendages out of the axis trace (use visible_span
  to mark the untraced portion). If plane is view, add off_plane_evidence explaining
  the departure of the main body relative to a visible support, with source frames.
  Use at least three
  different frames and give the visible interval along the body from 0 to 1.
  For parts with independent motion or occlusion, also name stable body landmarks,
  their fixed fractions (station) along the complete axis and small neighboring
  spans. Per frame, mark only visible landmark centers in tracks. A part that is
  out of frame or hidden retains its station but has no image coordinate.
  In any frame where both sides of the middle trunk are visible, add
  section_segment:[[x,y],[x,y]] to that sample. The two points should touch the
  opposite silhouette edges across the middle trunk, away from appendages or occlusion.
- {entity, representation:"assembly", evidence, proportions:[length,height,depth],
  parts:[{id,center:[x,y,z],size:[x,y,z]}], landmarks:[
  {id,local:[x,y,z]}], samples:[{frame,points:{landmark_id:[x,y]}}]} when a rigid
  prop has separate solid blocks with meaningful gaps. The parts are box proxies
  inside the unit envelope [-.5,.5], x along length, y up, z across. Mark consistent
  physical landmarks in at least three frames, four noncollinear points per pose
  when possible. Keep gaps empty. Existing templates remain the default.

occlusions: [{frame,front,back,polygon:[[x,y],...], front_landmark, back_landmark, evidence}], a tight visible
PATCH of the front object where it clearly hides the back object. Do not provide
a polygon for mere adjacency or entire objects. Use part IDs in front_part and
back_part only if listed as available in context. For a spline landmark, use
front_landmark or back_landmark to name the affected part of its curved body.
Use an explicit patch rather
than guessing which repeated member crosses an object. If the back object disappears
and reappears across a blocker, mark only directly visible blocker patches on frames
you can connect to that bracket, and flag back_fully_hidden when the silhouette is absent.
Where blockers hand off, mark both and avoid extrapolating boundary evidence to nearby frames.

member_ends: [{entity, frame, top:[x,y], bottom:[x,y], evidence}], only for a repeated
upright structure when both physical ends of the same particular member are visible.
Mark the top and floor contact on its centerline. Skip cropped or hidden ends.

supports: [{entity, surface, frame, point:[x,y], evidence}], for directly visible
foot contact of an articulated person with one of the listed support surfaces.
Describe the contact and mark the actual visible foot, omitting ambiguous cases.

part_supports: [{action, entity, part, surface, surface_part, frame, point:[x,y], evidence}].
Use the exact IDs listed in part_support_options. Mark a directly visible point
where the underside of the named actor part rests on the upper face of a named
rigid part, such as an object on a table or a body on a seat. Mark the touching
location for the actual action and omit the frame if the contact is hidden or the
represented parts do not reach it. Do not use this row for a hand grip or a side touch.

image_tracks: [{action, entity, frames:[frame,...], measures:["position","extent"], evidence}].
Use only when the nominated projection depends on the visible subject's image
position, movement or apparent size. Select at least three supplied frames
spanning that action, including before, during and after the relevant change.
List the measures needed to show that part of the action. The program will
measure the visible mask on those frames. Omit this row for a direction of
facing, articulation, image alignment with another object, a crop or an
occlusion transition. Use one row per action.

facing_tracks: [{action, entity, evidence, samples:[{frame, facing:"front"|"side"|"rear", evidence}]}].
Use for an action whose projected orientation concerns a recognizable rigid front, such as
turning to expose the rear. Use only entities whose source landmarks identify a physical
front and rear. Trace at least three supplied frames spanning the action. "front" or "rear"
allows a clear three-quarter view where the named end and its features are clearly visible;
choose "side" for a clear profile. Skip ambiguous, hidden or clipped ends. Explain each
sample with the end feature directly seen, such as the headlights or the rear closure.

axes: [{entity, frame, from_part, to_part, points:[[x,y],[x,y]],
        extra_landmarks:{landmark_id:[x,y]}, evidence}].
Use two visible points attached to opposite ends of a rigid body, named using
the provided pose landmarks. Especially mark any moment when their projected
angle or separation changes significantly. Provide at least one other visible
noncollinear point on the same rigid frame in extra_landmarks, where possible.

wall_regions: [{entity, frame, polygon:[[x,y],...], evidence}]. For a wall with a
planned opening, mark intact nearby wall material on the same side of any
foreground blockage as the opening. The polygon should surround the opening
in projection if feasible, but do not include the opening as visible material.
For a visible foreground terrain crest, mark its visible face only.
finite_observations: For a nominated action requiring finite_crossing and clearance
over a bounded physical edge/rail, return {action, obstacle, evidence,
views:[{frame, ends:[[x,y],[x,y]], thickness, evidence}],
stations:[{landmark OR part, before:{frame,point:[x,y]}, after:{frame,point:[x,y]}, evidence}]}.
Identify the actual transversal edge that the subject clears, rather than the enclosing
box, and mark the same two physical ends in the same order in several supplied views.
If visible, thickness is apparent width measured normal to that edge, as a fraction of
image width. Skip hidden edges and uncertain endpoints. Each station must be one of
the corresponding spline's named landmarks, or use part with an existing rigid proxy
part ID (occupancy for a single rigid box) and its physical center. Mark its directly visible position on a
before and after frame where you can bracket its passage. Follow source evidence for
the crossing direction and which obstacle is cleared, and use separate windows for
different body landmarks when supported. Do not invent a coordinate for a hidden end.
opening_observations: Use for a nominated finite_crossing through an aperture in a
listed wall, including an opening missing from the plan. Return {action, id, wall,
views:[{frame, uv:[[x,y],[x,y],[x,y],[x,y]]}], traversal:{keys:[{frame,distance}],
evidence}, evidence}. Give the opening a unique snake_case ID. Mark the four inner
corners clockwise from upper left. Give both upper corners in at least two
views and at least one directly visible lower corner across the views. Use null
for each hidden lower corner. A nearby unrelated edge is not a threshold.
Also include nearby intact wall_regions in those same frames. If the actor visibly
crosses the wall plane from the camera side, mark an approach, a near-threshold
frame and a recession using increasing distances in opening widths, with negative,
zero and positive values respectively. Omit traversal when depth order is ambiguous.
Return empty arrays for tools that lack direct source support.
"""


def list_of_dicts(value, limit):
    return [row for row in value[:limit] if isinstance(row, dict)] if isinstance(value, list) else []


def note(row):
    value = row.get("evidence")
    return value.strip()[:600] if isinstance(value, str) else ""


def normalize_failure(value, frames, entities=None):
    if not isinstance(value, dict) or value.get("stage") not in STAGES or not note(value):
        return None
    subject = value.get("entity")
    subject = subject.strip() if isinstance(subject, str) else None
    if entities is not None and subject not in entities:
        # A textual label may point to an event, but only a bound ID can re-query SAM.
        subject = None
    indices = value.get("frames")
    if isinstance(indices, str):
        indices = [
            int(match.group(1))
            for match in re.finditer(r"(?i)\bf(?:rame\s*)?(\d{1,5})", indices)
        ]
    usable = sorted({t for t in indices if type(t) is int and 0 <= t < frames})[:8] if isinstance(indices, list) else []
    return dict(stage=value["stage"], entity=subject, frames=usable, evidence=note(value)) if usable else None


def diagnostics(model):
    """Summarize factual render failures for frame retrieval, independent of IoU."""
    path = model / "final_events.json"
    if not path.is_file():
        return []
    findings = []
    for item in read_json(path).get("events", []):
        event = item.get("event", {})
        if item.get("kind") == "passage":
            failed = [dict(frame=sum(row["location"]["frames"])//2,
                           crossing= row["location"]["frames"], side=event["side"])
                      for row in item["crossings"] if not any(hit.get("side_matches") is not False for hit in row["hits"])]
            if failed:
                findings.append(dict(subject=event["subject"], obstacle=event["object"],
                                     part=event["object_part"], frames=failed))
            continue
        if item.get("kind") != "occludes" or event.get("basis") != "observed":
            continue
        frames = []
        for row in item["frames"]:
            if row["frame"] not in event.get("evidence_frames", ()):
                continue
            overlap, front = source_occlusion_counts(row)
            if not overlap or front * 2 < overlap:
                frames.append(dict(frame=row["frame"], overlap=overlap, front=front,
                                   occluders=row.get("source_region_occluders", {})))
        if frames:
            findings.append(dict(front=event["subject"], back=event["object"],
                                 front_part=event.get("subject_part"), back_part=event.get("object_part"),
                                 frames=frames))
    return findings


def frame_budget(n, focus, pose_frames):
    focus = list(dict.fromkeys(t for t in focus if type(t) is int and 0 <= t < n))
    adjacent = [t + d for t in focus for d in (-1, 1) if 0 <= t + d < n]
    overview = np.linspace(0, n - 1, min(n, 9)).round().astype(int).tolist()
    return sorted(list(dict.fromkeys(focus + adjacent[:4] + overview + pose_frames))[:MAX_VIEWS])


def scope_action_refill(proposals, actions):
    from tools.scene_data.action_constraints import reference_for, refill_predicates

    missing = {action['id']: refill_predicates(action) for action in actions}
    predicates = dict(image_tracks='projection', facing_tracks='projection', part_supports='contact',
                      finite_observations='finite_crossing', opening_observations='finite_crossing')
    depth_gaps = [(action['subject'], reference_for(action, 'depth_order'), action['frames'])
                  for action in actions if 'depth_order' in missing[action['id']]]

    def matches_depth_gap(row):
        front, back, frame = (row.get(key) for key in ('front', 'back', 'frame'))
        return type(frame) is int and any(
            frames[0] <= frame <= frames[-1] and ((front, back) == (subject, reference)
                or (back, front) == (subject, reference)) for subject, reference, frames in depth_gaps)

    scoped = {}
    for name, options in proposals.items():
        if name == 'occlusions':
            scoped[name] = [row for row in options if matches_depth_gap(row)]
            continue
        kind = predicates.get(name)
        scoped[name] = [row for row in options if kind and isinstance(row.get('action'), str)
                        and kind in missing.get(row['action'], ())]
    return scoped


def choose(run, plan_path, annotations_path, out, parent=None, *, action_refill=None, previous_dispatch=None,
           spline_refill=None, structure_focus=None):
    geometry = reference(run / "geometry/manifest.json")
    manifest, bundle = load_bundle(geometry["path"])
    rgb = np.load(verify(manifest["source_rgb"]), mmap_mode="r")
    plan = read_json(plan_path)
    annotations = read_json(annotations_path)
    annotation_input = read_json(verify(annotations["input"]))
    if annotation_input["geometry"] != geometry or annotation_input["source"] != manifest["source_rgb"]:
        raise ValueError("Dispatch annotations and video must belong to this automatic run")
    n = len(bundle["frame_indices"])
    previous = None
    prior_path = previous_dispatch or (out.parent/"dispatch_r0/dispatch.json" if parent else None)
    if prior_path and prior_path.is_file():
        previous = read_json(prior_path)
        prior_packet = read_json(verify(previous["input"]))
        if prior_packet["geometry"] != geometry:
            raise ValueError("Dispatch reuse must bind the same automatic geometry")
        verify(previous["response"])
    failure = None
    prior = []
    from tools.scene_data.proxy_templates import template_for

    entities = []
    for entity in plan["entities"]:
        template = template_for(entity["category"], entity) or {}
        names = list(template.get("landmarks", ()))
        names += [f"{part}_{side}" for part in template.get("sided_landmarks", ()) for side in ("near", "far")]
        entities.append(dict(id=entity["id"], label=entity["label"], category=entity["category"],
                             pose_landmarks=names, evidence=entity["evidence"]))
    if parent:
        packet = read_json(parent / "agent_review_packet.json")
        if packet["evidence"]["source_video"] != reference(run / "rgb.mp4"):
            raise ValueError("Dispatch repair must reference the same source")
        decision = read_json(parent / "agent_decision.json")
        failure = normalize_failure(decision.get("failure"), n, {e["id"] for e in entities}
                                    | {e["id"] for e in plan.get("structures", ())})
        known = {e["id"] for e in plan.get("structures", ())}
        if structure_focus:
            gaps = [row for row in read_json(structure_focus).get("structure_gaps", ()) if row["entity"] in known]
            if gaps:
                gap = max(gaps, key=lambda row: len(row["frames"]))
                detail = f"The fitted {gap['part']} does not project into the observed region in these frames."
                failure = normalize_failure(dict(stage="structure", entity=gap["entity"],
                                                 frames=gap["frames"], evidence=detail), n, known) or failure
        prior = diagnostics(parent)[:8]
        binding = packet["evidence"].get("part_binding")
        if binding:
            checks = read_json(verify(binding)).get("route_diagnostics", ())
            prior = [dict(subject=row["entity"], obstacle=row["obstacle"], reason="inconsistent_source_crossing",
                          part=item["part"], landmark=item["landmark"],
                          frames=[dict(frame=t) for t in item["frames"]])
                     for row in checks for item in row.get("rejected", ())][:4] + prior
    support = [row["id"] for row in plan.get("supports", [])]
    structures = plan.get("structures", [])
    focus = (failure or {}).get("frames", [])
    if not focus and prior:
        frames = Counter(row["frame"] for event in prior for row in event["frames"])
        focus = [t for t, _ in frames.most_common(4)]
    focus = list(focus)
    coverage = []
    if action_refill:
        from tools.scene_data.action_constraints import refill_predicates, reference_for

        previous_compile = read_json(action_refill)
        if previous_compile["inputs"]["plan"] != reference(plan_path):
            raise ValueError("Action refill must bind the active source plan")
        coverage = [action for action in previous_compile.get("action_coverage", [])
                    if action["required"] and refill_predicates(action)]
        wall_ids = {row["id"] for row in structures if row["kind"] == "wall"}
        def priority(action):
            missing_crossing = action["coverage"].get("finite_crossing", {}).get("status") == "evidence_insufficient"
            return (not (missing_crossing and reference_for(action, "finite_crossing") in wall_ids),
                    not missing_crossing)
        coverage = sorted(coverage, key=priority)[:3]
        focus = [t for action in coverage for t in action["frames"]][:10] + focus
    requested_splines = []
    if spline_refill:
        if previous is None:
            raise ValueError("Spline refill must extend an existing source dispatch")
        request = read_json(spline_refill)
        if request["geometry"] != geometry:
            raise ValueError("Spline refill must bind the active source geometry")
        requested_splines = request["targets"]
        focus = [t for row in requested_splines for t in row["frames"]] + focus
    action_frames = [t for action in plan.get("actions", []) if "finite_crossing" in action["predicates"]
                     for t in action["frames"]]
    focus += action_frames[:8]
    focus += [t for event in plan.get("tool_focus", []) for t in event["frames"]][:6]
    focus += [view["frame"] for opening in plan.get("passages", []) for view in opening["views"]][:4]
    pose_frames = [row["geometry_frame"] for row in annotations["observations"] if row["kind"] == "landmark"]
    frames = frame_budget(n, focus, pose_frames)
    context = dict(entities=entities, supports=support, structures=structures, openings=plan.get("passages", []),
                   actions=plan.get("actions", []), scene_analysis=plan.get("analysis"),
                   failed_render_checks=prior, reviewer_failure=failure,
                   source_frames=frames)
    if requested_splines:
        context["spline_refill"] = requested_splines
        ids = {row["entity"] for row in requested_splines}
        context["current_splines"] = [row for row in previous["representations"]
                                      if row.get("representation") == "spline" and row.get("entity") in ids]
    if coverage:
        context["part_support_options"] = previous_compile.get("part_support_options", {})
        context["action_evidence_gaps"] = [
            dict(id=a["id"],subject=a["subject"],reference=a["reference"],predicate_references=a.get("predicate_references",{}),
                 missing={k:a["coverage"][k]["reason"] for k in sorted(refill_predicates(a))}) for a in coverage]
        if previous:
            context["previous_finite_observations"] = previous.get("finite_observations", [])
            context["previous_opening_observations"] = previous.get("opening_observations", [])
    if parent:
        context["reviewer_note"] = decision.get("revision")
        scene_path = parent / "fit/scene.json"
        if scene_path.is_file():
            context["modeled_parts"] = {e["id"]: [p["id"] for p in e["parts"]]
                                        for e in read_json(scene_path)["entities"]}
    images = out / "images"
    images.mkdir()
    parts = [text_part(context)]
    refs = {}
    for t in frames:
        actual = int(bundle["frame_indices"][t])
        image = Image.fromarray(np.rint(np.clip(rgb[actual], 0, 1) * 255).astype(np.uint8))
        image.thumbnail((960, 960), Image.Resampling.LANCZOS)
        path = images / f"g{t:03d}.jpg"
        path.write_bytes(jpeg(image))
        refs[str(t)] = reference(path)
        parts += [text_part(dict(frame=t, source_frame=actual)), image_part(path)]
    record = dict(source=manifest["source_rgb"], geometry=geometry, plan=reference(plan_path),
                  annotations=reference(annotations_path), images=refs, context=context)
    write_json(out / "request.json", record)
    instruction = PROMPT
    if coverage:
        instruction += """
For action_evidence_gaps, return only directly witnessed evidence for the named missing predicates.
Use image_tracks or facing_tracks for projection, part_supports for contact,
finite_observations or opening_observations for finite_crossing, and occlusions for depth_order.
For depth_order, use the action subject and its named depth_order reference in the source-supported order.
Use the listed action IDs where the row has an action field. Leave all other arrays empty."""
    if requested_splines:
        instruction += """
For spline_refill, return only missing source samples for the listed frames,
reusing each entity's existing landmark IDs. For each requested frame, find
the centers of named landmarks directly visible. Omit hidden points. Return these
samples as rows with frame and tracks under spline representations with the same
entity ID. For section_frames also give section_segment with two points on opposite
visible torso boundaries, transverse to the local mid-body axis. Use the body
section itself and omit crop edges, foreground blockers, appendages, and estimates
for unseen edges. A section-only reply can be merged into the original axis frame.
Leave all other arrays empty."""
    raw, reply = chat_json(instruction, parts)
    write_json(out / "response.json", raw)
    proposals = {key: list_of_dicts(reply.get(key), limit) for key, limit in
                 (("representations", 8), ("occlusions", 32), ("axes", 32), ("wall_regions", 24), ("supports", 24), ("part_supports", 32), ("image_tracks", 12), ("facing_tracks", 12),
                  ("member_ends", 32), ("finite_observations", 12), ("opening_observations", 12))}
    if action_refill:
        proposals = scope_action_refill(proposals, coverage)
    if requested_splines:
        from tools.scene_data.spline_refill import merge_samples
        proposals = {name: list(previous.get(name, [])) if name != "representations" else
                     merge_samples(previous.get(name, []), values, requested_splines)
                     for name, values in proposals.items()}
    if previous:
        keys = {"representations": ("entity", "representation"),
                "occlusions": ("frame", "front", "back", "front_part", "back_part"),
                "axes": ("frame", "entity", "from_part", "to_part"),
                "wall_regions": ("frame", "entity"), "supports": ("frame", "entity", "surface"),
                "part_supports": ("frame", "action", "entity", "part", "surface", "surface_part"), "member_ends": ("frame", "entity", "top"),
                "image_tracks": ("action", "entity"), "facing_tracks": ("action", "entity"),
                "finite_observations": ("action", "obstacle", "views", "stations"),
                "opening_observations": ("action", "wall", "id")}
        for name, fields in keys.items():
            present = {tuple(repr(row.get(f)) for f in fields) for row in proposals[name]}
            proposals[name] += [row for row in previous.get(name, [])
                                if tuple(repr(row.get(f)) for f in fields) not in present]
        refs = prior_packet["images"] | refs
        frames = sorted(set(previous["frames"]) | set(frames))
        record = dict(record, images=refs, previous=reference(prior_path))
    write_json(out / "input.json", record)
    return dict(schema="scene_data.tool_dispatch.v1", input=reference(out / "input.json"),
                response=reference(out / "response.json"), usage=usage(raw), frames=frames, **proposals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source-run", "plan", "annotations", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--action-refill", type=Path)
    parser.add_argument("--previous-dispatch", type=Path)
    parser.add_argument("--spline-refill", type=Path)
    parser.add_argument("--structure-focus", type=Path)
    args = parser.parse_args()
    out = new_run(args.out)
    result = choose(inside(args.source_run), inside(args.plan), inside(args.annotations), out,
                    inside(args.parent) if args.parent else None,
                    action_refill=inside(args.action_refill) if args.action_refill else None,
                    previous_dispatch=inside(args.previous_dispatch) if args.previous_dispatch else None,
                    spline_refill=inside(args.spline_refill) if args.spline_refill else None,
                    structure_focus=inside(args.structure_focus) if args.structure_focus else None)
    write_json(out / "dispatch.json", result)


if __name__ == "__main__":
    main()
